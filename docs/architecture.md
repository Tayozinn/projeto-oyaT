# Arquitetura do ServerMind AI

O **ServerMind AI** é um assistente e agente de administração de servidores em **Rust puro**, com arquitetura organizada por domínios, cérebro trocável (`ModelBackend`) e motor Transformer próprio opcional (atualmente congelado até o fechamento do marco da Fase 5).

## Organização de Módulos (`src/`)

- **`src/main.rs` e `src/lib.rs`**: ponto de entrada minimalista (`ExitCode`), despacho tipado de subcomandos (`eval`, `train-neural`, `eval-neural`, `hw`) e testes integrados offline.
- **`src/agent/`** *(Fase 5 — agente somente-leitura)*:
  - `tools.rs`: trait `Tool` e `ReadonlyToolRegistry` com 7 ferramentas (`df`, `free`, `uptime`, `ss`, `systemctl_status`, `journalctl`, `docker_ps`), com validação estrita de tipos e chaves. Uma `Tool` apenas traduz JSON em `ValidatedCommand`; nunca executa.
  - `policy.rs`: allowlist estrita de binários, flags e posicionais (`verify_command_against_policy`) + lista de shells/mutadores proibidos. Fail-closed: qualquer retorno diferente de `Ok(Allowed)` é negado.
  - `runner.rs`: trait `CommandRunner`; `RealCommandRunner` executa direto via `std::process::Command` (sem shell), com `PAGER=""`, leitura limitada a 64 KiB por pipe e, no Unix, `CommandExt::process_group(0)` + `SIGKILL` no process group em timeout.
  - `audit.rs`: `AuditLogger` JSONL somente-acréscimo (`proposed`, `approved`, `denied`, `executed`) com leitura em streaming (`BufReader` + `VecDeque` limitado).
  - `sanitize.rs`: remoção de sequências ANSI, redação de segredos, truncamento, neutralização case-insensitive de `<tool_output>`/`</tool_output>` e escape de atributos XML.
  - `loop_runner.rs`: loop propor → política → auditar (fail-closed) → executar → observar, com deduplicação canônica pós-alias, limite de passos (4), limite de chamadas por passo (4), orçamento total (45 s), timeout por ferramenta (6 s limitado ao restante) e consolidação final (15 s).
  - `eval.rs`: suíte offline de 11 cenários roteirizados medindo política, loop, sanitização, deduplicação e fallback ```` ```tool_call ````.
- **`src/chat/`** *(domínio conversacional e backends)*:
  - `agent.rs`: `AgentSession` com histórico, memórias explícitas, troca de backend em sessão e modo agente (`agent_mode_enabled`, desligado por padrão).
  - `backend.rs`: trait `ModelBackend` com `OllamaBackend`, `NeuralBackend`, `ClaudeBackend` (normalização estrita de alternância `user`/`assistant`) e `OpenAiCompatBackend` (`gemini`, `groq`, `mistral`, `openrouter`, `openai` + presets `free-*`).
  - `ollama.rs`: cliente HTTP síncrono local (restrito a loopback + anti-SSRF), wire struct limpa sem metadados internos SQLite, streaming NDJSON com `timeout_override`, `num_ctx` adaptativo (`4096` chat / `8192` agente / `SERVERMIND_OLLAMA_NUM_CTX`).
  - `redaction.rs`: redação determinística de segredos (PEM incluindo `ENCRYPTED PRIVATE KEY`, URIs com credenciais inclusive `http`/`https`/`ftp`/`sftp` e aninhadas, `Bearer`, JWTs, prefixos de API, `chave=valor`, `-p<senha>`).
  - `config.rs`, `guardrails.rs`, `knowledge.rs`, `models.rs`, `storage.rs`: configuração ancorada ao diretório do `config.toml`, `SystemPromptMode::{Advisory, ReadonlyAgent}`, guardrails consultivos, KB local (`knowledge/sysadmin_kb.json`) e persistência SQLite transacional com rollback.
- **`src/cli/` e `src/app/`** *(interface e camada de aplicação)*:
  - `cli/`: `error.rs` (`CliError` com exit codes `0`/`1`/`2`/`130`), `repl.rs` (`enum Command`, tabela única para `:help`, `rustyline`, streaming por parágrafo), `eval.rs` (`clap`), `train.rs` (`clap`), `quantize.rs` e `hw.rs`.
  - `app/`: `corpus.rs`, `quantize.rs`, `marathon.rs` e `neural_service.rs`.
- **`src/eval/`** *(avaliação offline reproduzível)*:
  - `dataset.rs` (SHA-256 em Rust puro e validação de dados fictícios), `metrics.rs` (rubrica determinística 6 dimensões), `report.rs` (`report.json` + `report.md` com `backend`, `use_kb` e anti-sobrescrita atômica), `runner.rs` e `neural_eval.rs`.
- **`src/platform/`** *(infraestrutura transversal)*:
  - `hardware.rs`: sondagem de CPU/RAM (`GlobalMemoryStatusEx` / `/proc/meminfo`), orçamento `LowEnd8Gb`, detecção Vulkan/ROCm e benchmarks.
  - `signals.rs`: `CtrlCGuard` multiplataforma sem dependências externas (Win32 `SetConsoleCtrlHandler` no Windows; FFI POSIX `signal(SIGINT, ...)` em `#[cfg(unix)]`).
- **`src/neural/`** *(motor próprio — **congelado** até fechar a Fase 5)*:
  - Transformer Decoder-only em Rust puro (`mod.rs`), kernels CPU `AVX2+FMA` + thread pool (`ops.rs`), backend GPU Vulkan Compute + SPIR-V 1.3 (`gpu.rs`, `spirv.rs`), quantização `SMQ1` (`fp16`/`bf16`/`int8`/`int4`, `quant.rs`), tokenizer BPE (`tokenizer.rs`), treino com checkpoints atômicos e loss mascarada (`training.rs`), inferência com orçamento de RAM (`inference.rs`) e `ExperienceStore` em SQLite (`experience_store.rs`).

## Hardware-Alvo de Desenvolvimento

- Máquina principal de referência: **Intel Core i5-9600K (6 cores / 6 threads)**, **16 GB RAM**, **AMD Radeon RX 7600 (8 GB VRAM)** (Windows 11 + alvo Linux/Ubuntu para execução do agente e treino Vulkan).
- O motor neural próprio opera tanto em **CPU multi-thread (`AVX2+FMA`)** quanto em **GPU Vulkan Compute + SPIR-V 1.3** em Rust puro, sem dependências externas de ML.