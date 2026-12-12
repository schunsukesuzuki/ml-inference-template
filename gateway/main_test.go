package main

import (
    "net/http"
    "net/http/httptest"
    "strings"
    "testing"

    "google.golang.org/grpc/codes"
    "google.golang.org/grpc/status"
)

func TestRoundRobinSkipsUnhealthy(t *testing.T) {
    a,b,c:=&Backend{},&Backend{},&Backend{}
    a.alive.Store(true)
    c.alive.Store(true)
    lb:=&LoadBalancer{backends:[]*Backend{a,b,c}}
    if lb.getNextBackend()!=a {t.Fatal("first backend must be a")}
    if lb.getNextBackend()!=c {t.Fatal("unhealthy backend must be skipped")}
    a.alive.Store(false)
    c.alive.Store(false)
    if lb.getNextBackend()!=nil {t.Fatal("no healthy backend expected")}
}

func TestHTTPValidationAndUnavailable(t *testing.T) {
    h:=(&LoadBalancer{}).httpHandler()
    for _,tc:=range []struct{method,path,body string;code int}{
        {"GET","/predict","",405},
        {"POST","/predict","{",422},
        {"POST","/predict",`{"input_data":[1,2,3,4]}`,503},
        {"POST","/batch_predict","[null]",422},
        {"GET","/gateway/health","",503},
    }{
        w:=httptest.NewRecorder()
        h.ServeHTTP(w,httptest.NewRequest(tc.method,tc.path,strings.NewReader(tc.body)))
        if w.Code!=tc.code {t.Errorf("%s %s: got %d want %d",tc.method,tc.path,w.Code,tc.code)}
    }
    if httpStatus(status.Error(codes.DeadlineExceeded,"timeout"))!=http.StatusGatewayTimeout {t.Fatal("deadline mapping")}
}
