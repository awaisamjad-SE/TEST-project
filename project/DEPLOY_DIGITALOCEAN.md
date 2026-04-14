# DigitalOcean Docker Deployment

This setup keeps model artifacts out of GitHub and out of the Docker image. The container expects the models to be mounted at `/app/models`.

## 1) Prepare the droplet

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates curl
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
newgrp docker
docker version
docker compose version
```

## 2) Clone the app

```bash
git clone <YOUR_REPO_URL> fastapi-project
cd fastapi-project
```

## 3) Add the model files on the droplet

Create the model directory structure first:

```bash
mkdir -p models/Two-Stage
mkdir -p models/sentence_en
mkdir -p models/sentence_ur
mkdir -p models/word_en
mkdir -p models/word_ur
```

Upload the files from your drive or local machine into those folders. Example with `scp`:

```bash
scp -r ./models/* root@<DROPLET_IP>:/root/fastapi-project/models/
```

If you are copying from a mounted drive or another folder on the droplet, place the artifacts in the same directory layout.

## 4) Build and run

```bash
docker compose up -d --build
docker compose ps
```

## 5) Verify the app

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/health
```

## 6) If models were already tracked in Git

If the model binaries were committed previously, untrack them once so future commits stay clean:

```bash
git rm -r --cached models
git commit -m "Stop tracking model artifacts"
```

## Notes

- `MODEL_ROOT` defaults to `/app/models` inside the container.
- The image intentionally does not copy model files, so rebuilding the container does not bloat the image layers.
- The container runs on port `8000` by default.