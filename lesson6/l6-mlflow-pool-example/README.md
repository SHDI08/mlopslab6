### Installation
```bash
uv sync
```

### Workflow
```bash
dvc pull
python data_split.py
python train.py
```

### Run the tracking server
```bash
mlflow server --host 127.0.0.1 --port 8080
```

### Serve the model
```bash
mlflow models serve -m "models:/sk-learn-random-forest-reg-model/latest" -p 5000
```

### Test the model
```bash
curl -X POST http://127.0.0.1:5000/invocations \
  -H "Content-Type: application/json" \
  --data '{"inputs": [[1,2,3,4], [5,6,7,8], [9,10,11,12]]}'
```
