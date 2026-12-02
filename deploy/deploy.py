"""Deploy a new version of the classifier to the SageMaker serverless endpoint.

Run by GitHub Actions after the tests pass and the image is pushed to ECR:
    python deploy/deploy.py --image-uri <ecr image:tag> --model-data s3://.../model.tar.gz \
        --role-arn <sagemaker execution role> --version <git sha>

Each version gets its own SageMaker Model and EndpointConfig, named after the commit, so every
deployment can be traced back to the code that produced it. The endpoint then switches to the
new config. If the new version never becomes healthy, the update fails, the endpoint keeps
serving the previous version, and this script exits non-zero so the pipeline run shows red.
"""
import argparse
import json
import os
import sys
import time


def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)


def deploy(sm, runtime, image_uri, model_data, role_arn, version, cfg, waiter_delay=15):
    tag = f"{version[:7]}-{time.strftime('%Y%m%d%H%M%S')}"
    model_name = f"capstone-model-{tag}"
    config_name = f"capstone-cfg-{tag}"
    endpoint = cfg["endpoint_name"]

    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=role_arn,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data,
            "Environment": {"THRESHOLD": str(cfg["threshold"]), "MODEL_VERSION": version[:7]},
        },
    )
    print(f"Created model {model_name}")

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "ServerlessConfig": {"MemorySizeInMB": cfg["memory_mb"],
                                 "MaxConcurrency": cfg["max_concurrency"]},
        }],
    )
    print(f"Created endpoint config {config_name}")

    try:
        sm.describe_endpoint(EndpointName=endpoint)
        sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=config_name)
        print(f"Updating endpoint {endpoint}")
    except sm.exceptions.ClientError as exc:
        if "Could not find endpoint" not in str(exc):
            raise
        sm.create_endpoint(EndpointName=endpoint, EndpointConfigName=config_name)
        print(f"Creating endpoint {endpoint}")

    sm.get_waiter("endpoint_in_service").wait(
        EndpointName=endpoint, WaiterConfig={"Delay": waiter_delay, "MaxAttempts": 60})
    desc = sm.describe_endpoint(EndpointName=endpoint)
    if desc["EndpointConfigName"] != config_name:
        sys.exit(f"Update failed; endpoint is still on {desc['EndpointConfigName']}. "
                 f"Reason: {desc.get('FailureReason', 'see SageMaker console')}")
    print(f"Endpoint {endpoint} is InService on {config_name}")

    # Smoke test against the live endpoint: one known answer and the version we just shipped.
    resp = runtime.invoke_endpoint(EndpointName=endpoint, ContentType="application/json",
                                   Body=json.dumps({"text": "SQ *STARBUCKS #4412 SEATTLE WA"}))
    body = json.loads(resp["Body"].read())
    pred = body["predictions"][0]
    print("Smoke test:", json.dumps(pred))
    if body["model_version"] != version[:7] or pred["category"] != "Food & Dining":
        sys.exit("Smoke test failed")
    return model_name, config_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-uri", required=True)
    ap.add_argument("--model-data", required=True)
    ap.add_argument("--role-arn", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-2"))
    args = ap.parse_args()

    import boto3
    sm = boto3.client("sagemaker", region_name=args.region)
    runtime = boto3.client("sagemaker-runtime", region_name=args.region)
    deploy(sm, runtime, args.image_uri, args.model_data, args.role_arn, args.version, load_config())


if __name__ == "__main__":
    main()
