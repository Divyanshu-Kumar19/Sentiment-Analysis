import mlflow
import dagshub
mlflow.set_tracking_uri('https://dagshub.com/Divyanshu-Kumar19/mlops-mini-project.mlflow')

dagshub.init(repo_owner='Divyanshu-Kumar19', repo_name='mlops-mini-project', mlflow=True)

import mlflow
with mlflow.start_run():
  mlflow.log_param('parameter name', 'value')
  mlflow.log_metric('metric name', 1)