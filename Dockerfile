# Small, non-root, and no build toolchain in the final image.
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY gateway ./gateway
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 gateway
COPY --from=build /install /usr/local
COPY --chown=gateway:gateway config.offline.yaml /etc/llm-gateway/config.yaml
USER gateway
EXPOSE 8080

# Config path is overridable; mount your real config over /etc/llm-gateway.
ENV GATEWAY_CONFIG=/etc/llm-gateway/config.yaml

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz',timeout=2).status==200 else 1)"

ENTRYPOINT ["llm-gateway"]
CMD ["serve", "-c", "/etc/llm-gateway/config.yaml", "--host", "0.0.0.0", "--port", "8080"]
