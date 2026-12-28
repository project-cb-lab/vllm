# LWS

LeaderWorkerSet (LWS) is a Kubernetes API that aims to address common deployment patterns of AI/ML inference workloads.
A major use case is for multi-host/multi-node distributed inference.

vLLM can be deployed with [LWS](https://github.com/kubernetes-sigs/lws) on Kubernetes for distributed model serving.

## Prerequisites

- At least two Kubernetes nodes, each with 8 GPUs, are required.
- Install LWS by following the instructions found [here](https://lws.sigs.k8s.io/docs/installation/).

## Deploy and Serve

Deploy the following yaml file `lws.yaml` (we have examples that use multiprocessing or Ray):

??? code "lws.yaml"
    === "Multiprocessing (default)"
        ```yaml
        apiVersion: leaderworkerset.x-k8s.io/v1
        kind: LeaderWorkerSet
        metadata:
          name: vllm
        spec:
          replicas: 1
          leaderWorkerTemplate:
            size: 2
            restartPolicy: RecreateGroupOnPodRestart
            # one engine spans both pods: let the leader drain first (see
            # "Graceful shutdown and podTerminationPolicy" below)
            podTerminationPolicy: Sequential
            leaderTemplate:
              metadata:
                labels:
                  role: leader
              spec:
                terminationGracePeriodSeconds: 180
                containers:
                  - name: vllm-leader
                    image: docker.io/vllm/vllm-openai:latest
                    env:
                      - name: HF_TOKEN
                        value: <your-hf-token>
                    command:
                      - sh
                      - -c
                      - "vllm serve meta-llama/Meta-Llama-3.1-405B-Instruct --tensor-parallel-size 8 --pipeline-parallel-size $(LWS_GROUP_SIZE) --nnodes $(LWS_GROUP_SIZE) --node-rank $(LWS_WORKER_INDEX) --master-addr $(LWS_LEADER_ADDRESS) --port 8080 --shutdown-timeout 120"
                    resources:
                      limits:
                        nvidia.com/gpu: "8"
                        memory: 1124Gi
                        ephemeral-storage: 800Gi
                      requests:
                        ephemeral-storage: 800Gi
                        cpu: 125
                    ports:
                      - containerPort: 8080
                    readinessProbe:
                      tcpSocket:
                        port: 8080
                      initialDelaySeconds: 15
                      periodSeconds: 10
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
            workerTemplate:
              spec:
                terminationGracePeriodSeconds: 180
                containers:
                  - name: vllm-worker
                    image: docker.io/vllm/vllm-openai:latest
                    command:
                      - sh
                      - -c
                      - "vllm serve meta-llama/Meta-Llama-3.1-405B-Instruct --tensor-parallel-size 8 --pipeline-parallel-size $(LWS_GROUP_SIZE) --nnodes $(LWS_GROUP_SIZE) --node-rank $(LWS_WORKER_INDEX) --master-addr $(LWS_LEADER_ADDRESS) --headless --shutdown-timeout 120"
                    resources:
                      limits:
                        nvidia.com/gpu: "8"
                        memory: 1124Gi
                        ephemeral-storage: 800Gi
                      requests:
                        ephemeral-storage: 800Gi
                        cpu: 125
                    env:
                      - name: HF_TOKEN
                        value: <your-hf-token>
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
        ---
        apiVersion: v1
        kind: Service
        metadata:
          name: vllm-leader
        spec:
          ports:
            - name: http
              port: 8080
              protocol: TCP
              targetPort: 8080
          selector:
            leaderworkerset.sigs.k8s.io/name: vllm
            role: leader
          type: ClusterIP
        ```

    === "Ray"
        ```yaml
        apiVersion: leaderworkerset.x-k8s.io/v1
        kind: LeaderWorkerSet
        metadata:
          name: vllm
        spec:
          replicas: 1
          leaderWorkerTemplate:
            size: 2
            restartPolicy: RecreateGroupOnPodRestart
            leaderTemplate:
              metadata:
                labels:
                  role: leader
              spec:
                containers:
                  - name: vllm-leader
                    image: docker.io/vllm/vllm-openai:latest
                    env:
                      - name: HF_TOKEN
                        value: <your-hf-token>
                    command:
                      - sh
                      - -c
                      - "bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh leader --ray_cluster_size=$(LWS_GROUP_SIZE);
                        vllm serve meta-llama/Meta-Llama-3.1-405B-Instruct --port 8080 --tensor-parallel-size 8 --pipeline-parallel-size 2 --distributed-executor-backend ray"
                    resources:
                      limits:
                        nvidia.com/gpu: "8"
                        memory: 1124Gi
                        ephemeral-storage: 800Gi
                      requests:
                        ephemeral-storage: 800Gi
                        cpu: 125
                    ports:
                      - containerPort: 8080
                    readinessProbe:
                      tcpSocket:
                        port: 8080
                      initialDelaySeconds: 15
                      periodSeconds: 10
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
            workerTemplate:
              spec:
                containers:
                  - name: vllm-worker
                    image: docker.io/vllm/vllm-openai:latest
                    command:
                      - sh
                      - -c
                      - "bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh worker --ray_address=$(LWS_LEADER_ADDRESS)"
                    resources:
                      limits:
                        nvidia.com/gpu: "8"
                        memory: 1124Gi
                        ephemeral-storage: 800Gi
                      requests:
                        ephemeral-storage: 800Gi
                        cpu: 125
                    env:
                      - name: HF_TOKEN
                        value: <your-hf-token>
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
        ---
        apiVersion: v1
        kind: Service
        metadata:
          name: vllm-leader
        spec:
          ports:
            - name: http
              port: 8080
              protocol: TCP
              targetPort: 8080
          selector:
            leaderworkerset.sigs.k8s.io/name: vllm
            role: leader
          type: ClusterIP
        ```

```bash
kubectl apply -f lws.yaml
```

Verify the status of the pods:

```bash
kubectl get pods
```

Should get an output similar to this:

```bash
NAME       READY   STATUS    RESTARTS   AGE
vllm-0     1/1     Running   0          2s
vllm-0-1   1/1     Running   0          2s
```

Verify that the distributed tensor-parallel inference works:

=== "Multiprocessing (default)"
    ```bash
    kubectl logs vllm-0 | grep -i "Model loading"
    kubectl logs vllm-0-1 | grep -i "Model loading"
    ```

    Should get something similar to this:

    POD 0 (PP Rank 0)

    ```text
    (Worker_PP0_TP0 pid=601) INFO 04-28 08:16:58 [gpu_model_runner.py:4820] Model loading took 3.82 GiB memory and 157.996399 seconds
    ```

    POD 1 (PP Rank 1)

    ```text
    (Worker_PP1_TP0 pid=396) INFO 04-28 08:17:09 [gpu_model_runner.py:4820] Model loading took 3.82 GiB memory and 168.878781 seconds
    ```

=== "Ray"
    ```bash
    kubectl logs vllm-0 | grep -i "Loading model weights took"
    ```

    Should get something similar to this:

    ```text
    INFO 05-08 03:20:24 model_runner.py:173] Loading model weights took 0.1189 GB
    (RayWorkerWrapper pid=169, ip=10.20.0.197) INFO 05-08 03:20:28 model_runner.py:173] Loading model weights took 0.1189 GB
    ```

## Access ClusterIP service

```bash
# Listen on port 8080 locally, forwarding to the targetPort of the service's port 8080 in a pod selected by the service
kubectl port-forward svc/vllm-leader 8080:8080
```

The output should be similar to the following:

```text
Forwarding from 127.0.0.1:8080 -> 8080
Forwarding from [::1]:8080 -> 8080
```

## Serve the model

Open another terminal and send a request

```text
curl http://localhost:8080/v1/completions \
-H "Content-Type: application/json" \
-d '{
    "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "prompt": "San Francisco is a",
    "max_tokens": 7,
    "temperature": 0
}'
```

The output should be similar to the following

??? console "Output"
    ```text
    {
      "id": "cmpl-1bb34faba88b43f9862cfbfb2200949d",
      "object": "text_completion",
      "created": 1715138766,
      "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
      "choices": [
        {
          "index": 0,
          "text": " top destination for foodies, with",
          "logprobs": null,
          "finish_reason": "length",
          "stop_reason": null
        }
      ],
      "usage": {
        "prompt_tokens": 5,
        "total_tokens": 12,
        "completion_tokens": 7
      }
    }
    ```

## Graceful shutdown and `podTerminationPolicy`

LWS decides how the pods of one group stop through
[`spec.leaderWorkerTemplate.podTerminationPolicy`](https://lws.sigs.k8s.io/docs/developer-guide/recreation/):

| Value | Order |
| --- | --- |
| `Sequential` (default) | Workers are deleted only after the leader pod is fully gone |
| `Parallel` | Leader and workers receive SIGTERM at the same time |

Which policy is correct depends on whether **one engine spans the pods** or **each pod
hosts its own engine set**. The rule of thumb: *SIGTERM should reach every process that
owns in-flight requests, and must not reach — before the state-holder is done — any
process whose death breaks someone else's drain.*

### One engine across the pods (TP/PP): use `Sequential`

With `--nnodes`, `--node-rank` and `--master-addr`, the workers run `--headless` and all
ranks form a single engine. Only the leader holds requests: the API server and the
EngineCore run there, and the headless workers are stateless co-processors.

On SIGTERM, the leader stops accepting requests and drains in-flight ones for up to
`--shutdown-timeout`, then force-kills the engine. A headless TP/PP worker has nothing
to drain, so its SIGTERM handler exits immediately — `--shutdown-timeout` is not read
on that code path (`run_headless()` when `node_rank_within_dp > 0`).

That makes the deletion order decisive:

- With `Parallel`, the workers are gone within seconds while the leader sits out its
  whole drain against an engine that can no longer generate. Generation stops at that
  point and every in-flight request is cut mid-stream.
- With `Sequential` (the LWS default), workers are not deleted until the leader pod is
  fully gone, so the engine keeps generating through the leader's whole drain and
  requests that finish inside `--shutdown-timeout` complete normally.

```yaml
spec:
  leaderWorkerTemplate:
    # one engine spans the pods: let the leader drain first
    podTerminationPolicy: Sequential
```

### One engine set per pod (headless data parallel): use `Parallel`

With `--headless --data-parallel-size-local N`, each worker pod hosts complete DP
engines that own their own requests. On SIGTERM, each node's engines drain
independently, bounded by that node's `--shutdown-timeout` (`run_headless()` when
`node_rank_within_dp == 0`).

The leader is still the HTTP entry point: its API server proxies tokens from the remote
engines to the clients. Deleting the head first (`Sequential`) orphans the workers'
in-flight requests — nothing streams their tokens anymore — so they freeze and are cut.
Deleting all pods together (`Parallel`) lets every node drain at the same time, and the
head's API server streams everyone's tokens until they complete.

```yaml
spec:
  leaderWorkerTemplate:
    # every pod owns in-flight requests: drain them together
    podTerminationPolicy: Parallel
```

### Set the timeout and the grace period

- `--shutdown-timeout` defaults to `0`, which aborts in-flight requests immediately on
  SIGTERM. Set it explicitly on **every** pod, leader and workers alike.
- Size it against the longest expected in-flight request, plus margin. Requests that
  outlast the timeout are cut at the deadline, whatever the policy.
- `terminationGracePeriodSeconds` must exceed the timeout on every pod (for example
  `--shutdown-timeout 120` with a grace period of 180 s), otherwise the kubelet
  SIGKILLs the container mid-drain.
- A rolling update, a leader deletion and a worker deletion all recreate the whole
  group, and the first replacement of a running group still stops the old pods the old
  way. Remove the group from serving (stop routing traffic to it) before updating it,
  and wait until it is idle.

### What happens per operational scenario

| Event | One engine (TP/PP, `Sequential`) | DP engines per pod (`Parallel`) |
| --- | --- | --- |
| Leader deleted, or rolling update | Workers stay up; the leader drains; requests finish; then the workers are deleted and the group is replaced | All pods drain together; requests finish; then the group is replaced |
| Worker pod deleted | The group is recreated: the leader is deleted immediately too, and in-flight requests are cut | The group is recreated: the leader is deleted immediately too, and in-flight requests are cut |
| Any pod crashes | The surviving processes exit on their own (TP peer loss is self-detected) and the group is recreated | The other pods keep generating until the group is recreated |

Crashes are policy-independent: the processes exit on their own before any deletion
order applies, so recovery time is the same either way. Note that with a TP/PP engine
every in-flight request dies with the engine as soon as any rank is lost, while a DP
engine only loses the requests of the pod that failed.
