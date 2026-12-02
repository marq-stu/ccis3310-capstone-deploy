"""Container entry point. SageMaker starts the image as `docker run <image> serve`.

gunicorn would treat the extra "serve" argument as an error, so this script ignores whatever
arguments arrive and starts gunicorn with one worker on port 8080. Serverless endpoints load one
copy of the model per container, so one worker is the right setting.
"""
import os

os.chdir("/opt/program")
os.execvp("gunicorn", [
    "gunicorn",
    "--bind", "0.0.0.0:8080",
    "--workers", "1",
    "--timeout", "60",          # SageMaker gives each request 60 seconds
    "--access-logfile", "-",
    "serve:app",
])
