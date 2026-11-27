# MD-nafrec

[MessyDesk](https://github.com/OSC-JYU/MessyDesk) service for [nafrec](https://github.com/Kansallisarkisto-AI/nafrec):
historical Finnish and Swedish text recognition (RF-DETR line detection + the National Archives'
multicentury TrOCR model) on MessyDesk's own server, CPU or GPU.

It is the non-HPC twin of [MD-roihu-slurm](../MD-roihu-slurm) (`md-roihu-htr`): the same cruncher
(`htr`, one-to-many, output set "Recognised text"), the same models and nafrec options
(`--page_xml 1 --alto_xml 0 --output_json 0`, plus `NAFREC_OPTIONS`), and the same output per page:
`<name>.page.xml`, file type `page.xml`. A page without text gets a PAGE XML without text lines
(written with nafrec's own PAGE writer). MessyDesk-UI shows `page.xml` files as text or as text on
the source image; MD-text-base_fs's `pagexml2text` cruncher makes plain text from them.

Adapter: `elg` (HTTP). Port: 9016. Python 3.11+ is required by nafrec (the images use 3.12).

## Run locally

    python3.12 -m venv venv
    ./venv/bin/pip install -r requirements.txt        # CPU
    ./venv/bin/pip install -r requirements-gpu.txt    # or NVIDIA GPU (CUDA 13)
    ./venv/bin/python api.py

The models (about 2.3 GB) are downloaded from Hugging Face into `models/` on first use.

## Run as a container

    make build && make start            # CPU
    make build-gpu && make start-gpu    # NVIDIA GPU (podman CDI; docker: GPU_FLAGS="--gpus all")

With MessyDesk's local compose project running, the service and its consumer:

    podman-compose up -d --build                                    # CPU
    podman-compose -f compose.yaml -f compose.gpu.yaml up -d --build    # GPU

Models are kept in the `nafrec-models` volume.

## Configuration (env)

| Variable | Default | |
|---|---|---|
| `DEVICE` | `auto` (`cpu` in the CPU image, `cuda` in the GPU image) | `auto` uses CUDA when torch sees a GPU |
| `NAFREC_OPTIONS` | empty | extra nafrec options, e.g. `--trocr_batch_size 32` (see nafrec's README, "Arguments") |
| `CPU_PROCESSES` | 1 | nafrec's CPU pre/postprocessing workers, unless `--cpu_processes` is in `NAFREC_OPTIONS` |
| `PRELOAD_MODELS` | `false` (`true` in compose) | start nafrec at service start instead of on the first request |
| `MODELS_DIR` | `./models` (`/models` in images) | where the models are downloaded |
| `DETECTION_MODEL_PATH`, `RECOGNITION_MODEL_PATH` | | use models already on disk |
| `DETECTION_REPO`, `RECOGNITION_REPO` | the Kansallisarkisto models | Hugging Face repos to download |
| `MAX_CONTENT_SIZE` | 200 MB | input size limit |
| `CLEANUP_MAX_AGE_MS`, `CLEANUP_INTERVAL_MS` | 24 h, 1 h | sweep of old outputs and uploads |

nafrec starts its model worker and a pool of CPU processes once and keeps them for all requests.
The consumer sends one page at a time, so one CPU process (the default here, not nafrec's "half of
the cores") is enough; each one imports torch (about 400 MB). Raise `CPU_PROCESSES` only when
several consumers feed the same service. On a CPU the model worker uses all cores for one page;
expect from tens of seconds to a few minutes per page, more if the machine is short of memory.
