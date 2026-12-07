# MLOps Mini Project

Sentiment classification for tweets, built with DVC, MLflow, DagsHub, and a
Flask application. Python 3.13 or newer is required.

## Project structure

```text
.
├── data/                 # DVC-managed datasets and pipeline outputs
├── deploy/               # CodeDeploy hooks
├── docs/                 # Project documentation
├── flask_app/            # Flask inference application
├── models/               # DVC-managed model and vectorizer artifacts
├── notebooks/            # Exploration and experiments
├── scripts/              # Model promotion utilities
├── src/
│   ├── data/             # Data ingestion and preprocessing
│   ├── features/         # Feature engineering
│   ├── model/            # Training, evaluation, and registration
│   └── mlflow_tracking.py
├── tests/
├── dvc.yaml
└── requirements.txt
```

Generated datasets and model artifacts are managed by DVC, not committed to
Git. The `.dvc/config` file contains this project's S3 remote; keep it pointed
at your own bucket and region.

## Local setup

Use the Python 3.13 Conda environment, then install dependencies:

```powershell
conda activate ml313
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r flask_app/requirements.txt
```

If needed, create it first with `conda create --name ml313 python=3.13`.

Put your local credentials in the existing `.env` file at the project root.
`.env` is ignored by Git; never commit it or paste token values into issues,
chats, or source files.

### DagsHub / MLflow credentials

Create a DagsHub access token from your DagsHub account's user settings/access
tokens page. Set it as `DAGSHUB_PAT` in `.env`. The tracking helper loads the
file automatically and configures the MLflow tracking URI for
`Divyanshu-Kumar19/mlops-mini-project`.

For GitHub Actions, add a repository secret named `DAGSHUB_PAT` under
**Settings → Secrets and variables → Actions**. Do not put the token in YAML.

### Docker Hub image publishing

Add the Docker Hub username as the GitHub Actions repository secret
`DOCKER_HUB_USERNAME` and a Docker Hub access token with read/write permission
as `DOCKER_HUB_ACCESS_TOKEN`. On pushes to `master`, the pipeline logs in,
builds, and publishes `<username>/emotion1:latest`. Do not put the access
token in YAML.

### Amazon ECR image publishing

On pushes to `master`, the workflow also publishes the built image as
`658362403928.dkr.ecr.us-east-1.amazonaws.com/mlops-mini-project-ecr:latest`.
The ECR repository must exist, and the identity configured with
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` must have permission to push
to it as well as the S3 permissions required by DVC.

For automatic EC2 deployment, also add `EC2_HOST` (public DNS or IPv4),
`EC2_USER` (usually `ubuntu`), and `EC2_SSH_KEY` (the private key contents)
as repository secrets. Set `EC2_HOST` to the new instance's current public DNS
or IPv4. The EC2 instance needs Docker; AWS CLI and an attached ECR role are
not required because the workflow passes a short-lived ECR login token over
SSH. Do not send AWS access keys over SSH. Allow inbound TCP port 80 in its
security group. After the ECR push succeeds, the workflow replaces the
`mlops-ecr-app` container and passes `DAGSHUB_PAT` to it at runtime.

The workflow also packages the CodeDeploy app files, uploads a commit-specific
bundle to the configured DVC S3 bucket under `codedeploy/`, and starts a
deployment for application `mlops-mini-project-codeDeploy-App` and deployment
group `mlops-mini-project-deployment-group` in `us-east-1`. The GitHub Actions
AWS credentials need permission to upload the bundle and create deployments.
The EC2 CodeDeploy deployment group must be configured separately. Its
instances must have `/etc/mlops-mini-project.env` provisioned securely before
the `ApplicationStart` hook runs; never place the DagsHub token in the bundle.

### DVC / S3 credentials

The configured DVC remote uses AWS region `us-east-1`. Set an AWS access key
with only the S3 permissions required for the project's DVC bucket using
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in your local `.env`, or use
an IAM role/profile. For GitHub Actions, create repository secrets with those
same names. Never commit AWS keys.

The Python dotenv CLI loads `.env` for DVC commands:

```powershell
dotenv run -- dvc pull
dotenv run -- dvc repro
dotenv run -- dvc push
```

## Run the pipeline

After credentials are configured and the DVC remote is reachable:

```powershell
dotenv run -- dvc pull
dotenv run -- dvc repro
dotenv run -- dvc push
```

The evaluation and registration stages log to the configured DagsHub MLflow
tracking server. Registration assigns the `candidate` model alias. Promote a
candidate to the `champion` alias after validation:

```powershell
python -m scripts.promote_model
```

The Flask app serves predictions from `models:/my_model@champion`:

```powershell
python -m nltk.downloader stopwords wordnet
python -m flask_app.app
```

## Tests

```powershell
python test_environment.py
python -m unittest discover -s tests -v
```

The model-registry integration tests are skipped by default. To opt in, set
`RUN_DAGSHUB_TESTS=1` and export `DAGSHUB_PAT`. Flask route tests use mocked
model and vectorizer loaders.

## Deployment

The Docker image uses Python 3.13 and expects `models/vectorizer.pkl` to be
available in the build context, so pull DVC artifacts before building. At
runtime, provide `DAGSHUB_PAT` through a protected environment file at
`/etc/mlops-mini-project.env`; do not bake credentials into the image or
deployment scripts.
