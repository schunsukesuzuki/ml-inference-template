package main

import (
    "context"
    "encoding/json"
    "errors"
    "fmt"
    "io"
    "log"
    "net"
    "net/http"
    "net/http/httputil"
    "net/url"
    "os"
    "os/signal"
    "strings"
    "sync"
    "sync/atomic"
    "syscall"
    "time"

    pb "github.com/ml-inference-template/gateway/inferencev1"
    "google.golang.org/grpc"
    "google.golang.org/grpc/codes"
    "google.golang.org/grpc/credentials/insecure"
    "google.golang.org/grpc/status"
)

const rpcTimeout = 60 * time.Second
const maxBody = 4 << 20

type Backend struct {
    address string
    conn *grpc.ClientConn
    client pb.InferenceServiceClient
    proxy *httputil.ReverseProxy
    alive atomic.Bool
}

type LoadBalancer struct {
    pb.UnimplementedInferenceServiceServer
    backends []*Backend
    current atomic.Uint64
}

func (lb *LoadBalancer) getNextBackend() *Backend {
    n := len(lb.backends)
    if n == 0 { return nil }
    start := lb.current.Add(1) - 1
    for i := 0; i < n; i++ {
        b := lb.backends[(start+uint64(i))%uint64(n)]
        if b.alive.Load() { return b }
    }
    return nil
}

func (lb *LoadBalancer) backend() (*Backend, error) {
    b := lb.getNextBackend()
    if b == nil { return nil, status.Error(codes.Unavailable, "no healthy workers") }
    return b, nil
}

func markUnavailable(b *Backend, err error) {
    if status.Code(err) == codes.Unavailable {
        b.alive.Store(false)
    }
}

func (lb *LoadBalancer) Predict(ctx context.Context, req *pb.PredictionRequest) (*pb.PredictionResponse, error) {
    b, err := lb.backend()
    if err != nil { return nil, err }
    ctx, cancel := context.WithTimeout(ctx, rpcTimeout)
    defer cancel()
    resp, err := b.client.Predict(ctx, req)
    markUnavailable(b, err)
    return resp, err
}

func (lb *LoadBalancer) BatchPredict(ctx context.Context, req *pb.BatchPredictionRequest) (*pb.BatchPredictionResponse, error) {
    b, err := lb.backend()
    if err != nil { return nil, err }
    ctx, cancel := context.WithTimeout(ctx, rpcTimeout)
    defer cancel()
    resp, err := b.client.BatchPredict(ctx, req)
    markUnavailable(b, err)
    return resp, err
}

func (lb *LoadBalancer) Health(ctx context.Context, req *pb.HealthRequest) (*pb.HealthResponse, error) {
    b, err := lb.backend()
    if err != nil { return nil, err }
    ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
    defer cancel()
    resp, err := b.client.Health(ctx, req)
    markUnavailable(b, err)
    return resp, err
}

func (lb *LoadBalancer) probe(ctx context.Context) {
    var wg sync.WaitGroup
    for _, b := range lb.backends {
        wg.Add(1)
        go func(b *Backend) {
            defer wg.Done()
            c, cancel := context.WithTimeout(ctx, 3*time.Second)
            defer cancel()
            res, err := b.client.Health(c, &pb.HealthRequest{})
            healthy := err == nil && res.GetModelLoaded() && res.GetStatus() == "healthy"
            if old := b.alive.Swap(healthy); old != healthy {
                log.Printf("worker %s healthy=%t", b.address, healthy)
            }
        }(b)
    }
    wg.Wait()
}

func (lb *LoadBalancer) healthCheck(ctx context.Context) {
    lb.probe(ctx)
    ticker := time.NewTicker(5*time.Second)
    defer ticker.Stop()
    for {
        select {
        case <-ctx.Done(): return
        case <-ticker.C: lb.probe(ctx)
        }
    }
}

func writeJSON(w http.ResponseWriter, code int, v any) {
    w.Header().Set("Content-Type", "application/json")
    w.WriteHeader(code)
    if err := json.NewEncoder(w).Encode(v); err != nil { log.Printf("encode response: %v", err) }
}

func httpStatus(err error) int {
    switch status.Code(err) {
    case codes.InvalidArgument: return http.StatusUnprocessableEntity
    case codes.Unavailable: return http.StatusServiceUnavailable
    case codes.DeadlineExceeded: return http.StatusGatewayTimeout
    case codes.Canceled: return http.StatusRequestTimeout
    case codes.ResourceExhausted: return http.StatusTooManyRequests
    default: return http.StatusInternalServerError
    }
}

func writeRPCError(w http.ResponseWriter, err error) {
    writeJSON(w, httpStatus(err), map[string]string{"detail": status.Convert(err).Message()})
}

func decodeJSON(w http.ResponseWriter, r *http.Request, dst any) bool {
    r.Body = http.MaxBytesReader(w, r.Body, maxBody)
    dec := json.NewDecoder(r.Body)
    if err := dec.Decode(dst); err != nil {
        var tooLarge *http.MaxBytesError
        if errors.As(err, &tooLarge) {
            writeJSON(w, http.StatusRequestEntityTooLarge, map[string]string{"detail": "request body too large"})
        } else {
            writeJSON(w, http.StatusUnprocessableEntity, map[string]string{"detail": "invalid JSON request"})
        }
        return false
    }
    if err := dec.Decode(new(any)); err != io.EOF {
        writeJSON(w, http.StatusUnprocessableEntity, map[string]string{"detail": "expected one JSON value"})
        return false
    }
    return true
}

func requireMethod(w http.ResponseWriter, r *http.Request, method string) bool {
    if r.Method == method { return true }
    w.Header().Set("Allow", method)
    writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"detail": "method not allowed"})
    return false
}

// Keep the legacy REST field names and nullable probabilities.
type restPrediction struct {
    Prediction []float64 `json:"prediction"`
    WorkerID string `json:"worker_id"`
    InferenceTimeMS float64 `json:"inference_time_ms"`
    Probabilities []float64 `json:"probabilities"`
}

func toREST(p *pb.PredictionResponse) restPrediction {
    return restPrediction{p.GetPrediction(), p.GetWorkerId(), p.GetInferenceTimeMs(), p.GetProbabilities()}
}

func (lb *LoadBalancer) httpHandler() http.Handler {
    mux := http.NewServeMux()
    mux.HandleFunc("/predict", func(w http.ResponseWriter, r *http.Request) {
        if !requireMethod(w,r,http.MethodPost) { return }
        var req pb.PredictionRequest
        if !decodeJSON(w,r,&req) { return }
        res, err := lb.Predict(r.Context(),&req)
        if err != nil { writeRPCError(w,err); return }
        writeJSON(w,http.StatusOK,toREST(res))
    })
    mux.HandleFunc("/batch_predict",func(w http.ResponseWriter,r *http.Request) {
        if !requireMethod(w,r,http.MethodPost) { return }
        var requests []*pb.PredictionRequest
        if !decodeJSON(w,r,&requests) { return }
        for _, req := range requests {
            if req == nil {
                writeJSON(w,http.StatusUnprocessableEntity,map[string]string{"detail":"null batch item"})
                return
            }
        }
        res,err := lb.BatchPredict(r.Context(),&pb.BatchPredictionRequest{Requests:requests})
        if err != nil { writeRPCError(w,err); return }
        out := make([]restPrediction,0,len(res.GetResponses()))
        for _, p := range res.GetResponses() { out = append(out,toREST(p)) }
        writeJSON(w,http.StatusOK,out)
    })
    mux.HandleFunc("/health",func(w http.ResponseWriter,r *http.Request) {
        if !requireMethod(w,r,http.MethodGet) { return }
        res,err := lb.Health(r.Context(),&pb.HealthRequest{})
        if err != nil { writeRPCError(w,err); return }
        writeJSON(w,http.StatusOK,map[string]any{
            "status":res.GetStatus(),"worker_id":res.GetWorkerId(),
            "gpu_id":res.GetGpuId(),"model_loaded":res.GetModelLoaded(),
        })
    })
    mux.HandleFunc("/gateway/health",func(w http.ResponseWriter,r *http.Request) {
        if !requireMethod(w,r,http.MethodGet) { return }
        n:=0
        for _,b:=range lb.backends { if b.alive.Load() { n++ } }
        state,code:="healthy",http.StatusOK
        if n==0 { state,code="unhealthy",http.StatusServiceUnavailable } else if n<len(lb.backends) { state="degraded" }
        writeJSON(w,code,map[string]any{"status":state,"alive_backends":n,"total_backends":len(lb.backends)})
    })
    mux.HandleFunc("/gateway/info",func(w http.ResponseWriter,r *http.Request) {
        if !requireMethod(w,r,http.MethodGet) { return }
        writeJSON(w,http.StatusOK,map[string]any{"gateway":"ml-inference-gateway","version":"2.0.0","transport":"grpc","backends":len(lb.backends)})
    })
    // Preserve the FastAPI documentation and auxiliary HTTP endpoints.
    mux.HandleFunc("/",func(w http.ResponseWriter,r *http.Request) {
        switch r.URL.Path {
        case "/", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/metrics":
            b,err:=lb.backend()
            if err!=nil { writeRPCError(w,err);return }
            b.proxy.ServeHTTP(w,r)
        default: http.NotFound(w,r)
        }
    })
    return http.HandlerFunc(func(w http.ResponseWriter,r *http.Request) {
        start:=time.Now()
        mux.ServeHTTP(w,r)
        log.Printf("%s %s duration=%s",r.Method,r.URL.Path,time.Since(start))
    })
}

func env(key, fallback string) string {
    if v:=os.Getenv(key); v!="" {return v}
    return fallback
}

func main() {
    lb:=&LoadBalancer{}
    for _, raw:=range strings.Split(os.Getenv("WORKERS"),",") {
        addr:=strings.TrimSpace(raw)
        if addr=="" {continue}
        host,_,err:=net.SplitHostPort(addr)
        if err!=nil {log.Fatalf("invalid WORKERS address %q: %v",addr,err)}
        conn,err:=grpc.NewClient(addr,grpc.WithTransportCredentials(insecure.NewCredentials()))
        if err!=nil {log.Fatal(err)}
        target:=&url.URL{Scheme:"http",Host:net.JoinHostPort(host,env("WORKER_HTTP_PORT","8000"))}
        lb.backends=append(lb.backends,&Backend{address:addr,conn:conn,client:pb.NewInferenceServiceClient(conn),proxy:httputil.NewSingleHostReverseProxy(target)})
    }
    if len(lb.backends)==0 {log.Fatal("WORKERS must contain at least one host:port")}
    defer func(){for _,b:=range lb.backends {_=b.conn.Close()}}()

    ctx,cancel:=signal.NotifyContext(context.Background(),os.Interrupt,syscall.SIGTERM)
    defer cancel()
    go lb.healthCheck(ctx)
    httpServer:=&http.Server{Addr:":"+env("PORT","8080"),Handler:lb.httpHandler(),ReadTimeout:15*time.Second,WriteTimeout:65*time.Second,IdleTimeout:120*time.Second}
    listener,err:=net.Listen("tcp",":"+env("GRPC_PORT","50051"))
    if err!=nil {log.Fatal(err)}
    grpcServer:=grpc.NewServer()
    pb.RegisterInferenceServiceServer(grpcServer,lb)
    errs:=make(chan error,2)
    go func(){errs<-httpServer.ListenAndServe()}()
    go func(){errs<-grpcServer.Serve(listener)}()
    log.Printf("REST %s; gRPC %s; workers=%d",httpServer.Addr,listener.Addr(),len(lb.backends))

    select {
    case <-ctx.Done():
    case err:=<-errs:
        if err!=nil && !errors.Is(err,http.ErrServerClosed) && !errors.Is(err,grpc.ErrServerStopped) {log.Printf("server stopped: %v",err)}
        cancel()
    }
    shutdownCtx,done:=context.WithTimeout(context.Background(),10*time.Second)
    defer done()
    grpcDone:=make(chan struct{})
    go func(){grpcServer.GracefulStop();close(grpcDone)}()
    if err:=httpServer.Shutdown(shutdownCtx);err!=nil {log.Printf("HTTP shutdown: %v",err);_ = httpServer.Close()}
    select {case <-grpcDone: case <-shutdownCtx.Done():grpcServer.Stop()}
    fmt.Println("Gateway stopped")
}
