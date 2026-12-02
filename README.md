# ccis3310-capstone-deploy

Deployment pipeline for the Millennial Budget Assistant transaction classifier
(CCIS 3310 capstone, Hallmark University, Fall II 2026).

- `app/serve.py`: Flask inference server (SageMaker container contract: `/ping`, `/invocations`, port 8080)
- `Dockerfile`: inference image, pushed to Amazon ECR
- `tests/`: checks that run before every deployment, including known answers from the Week 5 report
- `deploy/deploy.py`: creates a versioned SageMaker Model and serverless EndpointConfig, then updates the endpoint
- `.github/workflows/deploy.yml`: GitHub Actions pipeline (test → build → push → deploy), signed in to AWS with OIDC
- `config.json`: endpoint name, needs-review threshold, serverless memory and concurrency

The model artifact (`tfidf_vectorizer.joblib` + `logreg_final.joblib`) is not stored here. It is
packaged as `model.tar.gz` in `s3://ccis3310-amarquez-capstone/week6/model/`.

Example request:

```json
{"instances": ["SQ *STARBUCKS #4412 SEATTLE WA", "ZXQ 99381 UNKNOWN"]}
```
