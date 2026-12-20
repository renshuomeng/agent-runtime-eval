FROM python:3.12-slim
WORKDIR /app
COPY README.md LICENSE pyproject.toml ./
COPY src/ src/
COPY examples/ examples/
RUN pip install --no-cache-dir . && mkdir reports && chown 10001 reports
USER 10001
ENTRYPOINT ["python", "-m", "agent_runtime_eval"]
CMD ["benchmark"]
