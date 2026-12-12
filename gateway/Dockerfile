FROM golang:1.23-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
RUN go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.35.2 \
    && go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.5.1

WORKDIR /build/gateway
COPY gateway/ ./
COPY proto/ /build/proto/
RUN protoc -I /build/proto \
    --go_out=. --go_opt=module=github.com/ml-inference-template/gateway \
    --go-grpc_out=. --go-grpc_opt=module=github.com/ml-inference-template/gateway \
    /build/proto/inference.proto
RUN go mod tidy && go test ./... && CGO_ENABLED=0 go build -trimpath -o /gateway .

FROM alpine:3.21
RUN apk add --no-cache ca-certificates && adduser -D -u 1000 appuser
COPY --from=builder /gateway /usr/local/bin/gateway
USER appuser
EXPOSE 8080 50051
ENTRYPOINT ["/usr/local/bin/gateway"]
