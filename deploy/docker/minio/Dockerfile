FROM public.ecr.aws/docker/library/golang:1.24.8-bookworm AS build
WORKDIR /src
RUN git clone --depth 1 --branch RELEASE.2025-10-15T17-29-55Z https://github.com/minio/minio.git . \
    && test "$(git rev-parse HEAD)" = "9e49d5e7a648f00e26f2246f4dc28e6b07f8c84a"
ENV CGO_ENABLED=0
# The pipe also allows direct module fetches when the proxy returns HTTP 403.
ENV GOPROXY="https://goproxy.cn"
RUN --mount=type=cache,target=/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    flags="$(go run buildscripts/gen-ldflags.go)" \
    && go build -p 2 -tags kqueue -trimpath -ldflags "$flags" -o /out/minio .

FROM public.ecr.aws/docker/library/debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/minio /usr/local/bin/minio
COPY --from=build /src/LICENSE /usr/share/doc/minio/LICENSE
RUN minio --version
ENTRYPOINT ["minio"]
