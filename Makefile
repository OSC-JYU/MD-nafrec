VERSION := 0.1
REPOSITORY := localhost
IMAGE := md-nafrec
IMAGE_GPU := md-nafrec-gpu
PORT := 9016
# podman with the NVIDIA CDI spec; with docker use GPU_FLAGS="--gpus all"
GPU_FLAGS ?= --device nvidia.com/gpu=all

ifneq (,$(wildcard .env))
    include .env
    export
endif

build:
	docker build -t $(REPOSITORY)/messydesk/$(IMAGE):$(VERSION) .

build-gpu:
	docker build -f Dockerfile.gpu -t $(REPOSITORY)/messydesk/$(IMAGE_GPU):$(VERSION) .

start:
	docker run -d --name $(IMAGE) \
		-p $(PORT):9016 \
		--replace \
		-v nafrec-models:/models \
		-e NAFREC_OPTIONS="$(NAFREC_OPTIONS)" \
		--restart unless-stopped \
		$(REPOSITORY)/messydesk/$(IMAGE):$(VERSION)

start-gpu:
	docker run -d --name $(IMAGE) \
		-p $(PORT):9016 \
		--replace \
		$(GPU_FLAGS) \
		-v nafrec-models:/models \
		-e NAFREC_OPTIONS="$(NAFREC_OPTIONS)" \
		--restart unless-stopped \
		$(REPOSITORY)/messydesk/$(IMAGE_GPU):$(VERSION)

stop:
	docker stop $(IMAGE)
	docker rm $(IMAGE)

restart:
	docker stop $(IMAGE)
	docker rm $(IMAGE)
	$(MAKE) start

restart-gpu:
	docker stop $(IMAGE)
	docker rm $(IMAGE)
	$(MAKE) start-gpu

logs:
	docker logs -f $(IMAGE)

bash:
	docker exec -it $(IMAGE) bash

.PHONY: build build-gpu start start-gpu stop restart restart-gpu logs bash
