# Package Descriptions

This document describes each major Java package in `org.beehive.gpullama3`.

## Root package

- **`LlamaApp`** — Main entry point. Parses CLI options, loads the model from a GGUF file, creates a sampler, and runs inference.
- **`Options`** — Record holding all CLI configuration (model path, temperature, top-p, prompt, etc.).

## `auxiliary/`

Utility classes: `Timer` for timing, `Parallel` for parallel execution helpers, `Pair`/`Tuple2` for simple data holders, `Utf8Mask` for UTF-8 handling, and `LastRunMetrics` for tracking inference performance stats.

## `model/`

The model abstraction layer. Core types:

- **`Model`** interface and **`AbstractModel`** base class — define the contract for running inference (interactive chat, single-prompt).
- **`ModelType`** enum — identifies supported model families (Llama, Mistral, Qwen2, Qwen3, Phi3, Granite) and dispatches to the correct loader.
- **`Configuration`** interface — model hyperparameters (context length, head count, layer count, etc.), with per-family implementations like `LlamaConfiguration`, `Qwen3Configuration`.

### `model/<family>/` subpackages

Per-model subpackages (e.g. `llama/`, `qwen3/`, `granite/`) each contain the concrete model class and its configuration record.

### `model/loader/`

`ModelLoader` detects model type from GGUF metadata; `AbstractModelLoader` handles GGUF parsing and tensor loading. One loader subclass per model family (e.g. `LlamaModelLoader`, `Qwen3ModelLoader`).

### `model/format/`

Chat format implementations per model family. Handles prompt templates, special tokens, and stop conditions (e.g. `LlamaChatFormat`, `Qwen3ChatFormat`).

## `inference/`

The inference engine:

- **`InferenceCore`** — Low-level forward pass: RMSNorm, attention, feed-forward network. Has separate CPU (`forwardJava`) and GPU (`forwardTornadoVM`) paths.
- **`InferenceEngine`** — Token generation loop. Processes the prompt (prefill) then generates tokens autoregressively until a stop condition.

### `inference/state/`

KV cache and intermediate computation buffers. `State` interface with per-model implementations (`LlamaState`, `Qwen3State`, `GraniteState`, etc.).

### `inference/weights/`

Split into two sub-packages:

- **`standard/`** — CPU weights backed by `FloatTensor` (e.g. `LlamaStandardWeights`).
- **`tornado/`** — GPU weights backed by `TornadoTensor` (e.g. `LlamaTornadoWeights`).

### `inference/sampler/`

Token sampling: `Sampler` interface, `ToppSampler` (nucleus sampling), `CategoricalSampler`.

### `inference/operation/`

Shared ops like `RoPE` (rotary position embeddings).

## `tensor/`

Tensor data structures and GGUF file parsing:

- **`GGUF`** — Parser for the GGUF model file format (reads header, metadata, tensor data).
- **`GGMLType`** — Enum of quantization formats (F32, F16, Q8_0, Q4_0).
- **`GGMLTensorEntry`** / **`MetadataValueType`** / **`Float16`** — Supporting types for GGUF parsing and FP16 conversion.

### `tensor/standard/`

CPU tensor implementations using the Java Vector API: `FloatTensor` (abstract), `FP32FloatTensor`, `FP16FloatTensor`, `Q8_0FloatTensor`, `Q4_0FloatTensor`, `ArrayFloatTensor`.

### `tensor/tornado/`

GPU tensor implementations for TornadoVM: `TornadoTensor` (abstract), `FP16TornadoTensor`, `FP32TornadoTensor`, `Q8_0TornadoTensor`.

## `tokenizer/`

BPE tokenizer implementations, one per model family (`LlamaTokenizer`, `MistralTokenizer`, `Qwen3Tokenizer`, etc.) plus `Vocabulary` which loads the token dictionary from GGUF metadata. Each tokenizer handles its family's specific encoding/decoding rules.

## `tornadovm/`

GPU execution layer via TornadoVM:

- **`TornadoVMMasterPlan`** — Top-level orchestrator: initializes TornadoVM, builds execution plans, JIT-compiles kernels, transfers weights to GPU memory. Created once per session.
- **`GenericLayerPlanner`** interface — Defines how transformer layers map to TornadoVM task graphs.

### `tornadovm/kernels/`

GPU compute kernels written as static Java methods (TornadoVM compiles them to OpenCL/PTX at runtime). `TransformerComputeKernels` has shared ops; model-specific kernels exist in `Qwen2Kernels`, `Qwen3Kernels`, `GraniteKernels`, `Phi3Kernels`.

### `tornadovm/layerplanner/`

Strategies for building GPU execution plans, organized by:

- **`base/`** — `QuantizedLayerPlanner` and factory for selecting planners.
- **`quantization/`** — Per-quantization-format planners (`FP16LayerPlanner`, `Q8_0LayerPlanner`).
- **`model/fp16/`** and **`model/q8_0/`** — Model-specific planners per quantization (e.g. `LlamaFP16LayerPlanner`, `Qwen3Q8_0LayerPlanner`).
- **`strategy/`** — `SchedulerDetectionService` and `SchedulerType` for selecting GPU execution strategies.
- **`WorkerGridFactory`** — Configures GPU work-group sizes.
