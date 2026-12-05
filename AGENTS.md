# Contexto do projeto para agentes (Antigravity)

Leia este arquivo primeiro. A fonte da verdade do plano é [`docs/PLANO_EVOLUCAO.md`](docs/PLANO_EVOLUCAO.md); este arquivo só diz **onde estamos** e **como trabalhar aqui**. Se os dois divergirem, vale o plano.

## O que é o projeto
ServerMind AI: assistente de administração de servidores em Rust puro, com chat no terminal (REPL), backends trocáveis (`ollama`, `neural`, `claude` e presets gratuitos como `free-groq`/`free-gemini`) e um motor Transformer próprio (ServerMind Neural, CPU/Vulkan). Idioma do projeto e da conversa com o usuário: **português do Brasil**.

## Onde estamos (atualizado em 04/12/2026)
- **Fase ativa: 5, agente somente leitura.** O marco ainda **não está fechado**. Fases 0 a 4 estão concluídas.
- **Pronto e testado no Windows** (`cargo test --locked`: 234 unitários + 1 de integração = 235 passando, 0 falhas, 6 benchmarks neurais ignorados; `fmt` e `clippy --all-targets --locked -- -D warnings` limpos):
  - `src/agent/` com `tools.rs` (7 ferramentas com validação estrita de booleanos/chaves), `policy.rs` (allowlist estrita de binários, flags e posicionais; sem shell), `runner.rs` (`PAGER=""`, `process_group(0)` + `SIGKILL` no grupo em timeout no Unix), `audit.rs` (append-only fail-closed + leitura em streaming com janela limitada), `sanitize.rs` (neutralização case-insensitive de `<tool_output>` + escape de atributos XML), `loop_runner.rs` (4 passos, até 4 chamadas/passo, 45 s total, 6 s/ferramenta, 15 s consolidação, deduplicação canônica pós-alias) e `eval.rs` (11 cenários offline cobrindo todas as 7 ferramentas).
  - `src/chat/` endurecido: `SystemPromptMode::{Advisory, ReadonlyAgent}` sem contradição no `:agent on`, normalização de `tool_calls: null` / `arguments: ""` em `OpenAiCompatBackend` e `OllamaClient`, `ClaudeBackend` com alternância estrita `user`/`assistant`, `OllamaClient` com wire struct limpa + `num_ctx` adaptativo (`8192` agente / `4096` chat / `SERVERMIND_OLLAMA_NUM_CTX`) + `timeout_override` no streaming, redação de `ENCRYPTED PRIVATE KEY` e URIs `http`/`https`/`ftp`/`sftp` (inclusive aninhadas).
  - `src/eval/` registra `backend` e `use_kb` em `report.json`/`report.md`; `src/platform/signals.rs` implementa `CtrlCGuard` POSIX `SIGINT` em `#[cfg(unix)]`; `.github/workflows/ci.yml` roda em `ubuntu-latest` e `windows-latest`.
  - REPL: `:agent on|off|status|audit [n]|eval`. O agente vem **desligado por padrão**.
- **Nunca validado num Ubuntu real.** As ferramentas só funcionam em Linux. Os 4 testes `#[cfg(unix)]` do `RealCommandRunner` (`echo`, `sleep`, `head`, processo neto) e o teste `#[cfg(unix)]` do `CtrlCGuard` (`raise(SIGINT)`) **só rodam de verdade no Ubuntu/CI Linux**; no Windows passam vazios.

## Próximo passo imediato (no Ubuntu)
1. `cargo fmt --check && cargo clippy --all-targets --locked -- -D warnings && cargo test --locked` e conferir se todos os testes `#[cfg(unix)]` (`runner.rs` e `signals.rs`) passam de fato.
2. `:agent on` com Ollama local, depois com `free-groq`/`free-gemini`. Ver se o modelo chama as ferramentas e se o `:agent audit` registra tudo. Registrar o resultado no plano.
3. Gerar o baseline do `eval` do agente (hoje o `:agent eval` usa 11 cenários roteirizados: mede política e loop, **não** a qualidade de um modelo).
4. Decisões ainda abertas, perguntar ao usuário antes de decidir: padrão do chat (hoje desligado), allowlist final, limites (4 passos, 4 chamadas/passo, 45 s, 6 s por ferramenta, 15 s consolidação) e se `:agent eval` fica como comando.
5. Só depois de fechar o marco da Fase 5: a frente do neural combinada com o usuário (B15 + B16, schedule de LR por passos, early stopping; dataset denso com ToolCalls; treino limpo na RX 7600 e medição no mesmo `eval`).

## Regras de trabalho (resumo das "Regras de ouro" do plano)
1. Uma fase ativa por vez; no máximo 2 tarefas abertas.
2. Cada tarefa cabe em 2 a 3 horas; senão, quebre.
3. Em bug, o teste que falha vem primeiro.
4. Não misture mover código com mudar comportamento no mesmo commit.
5. Antes de commitar: `cargo fmt`, `cargo clippy --all-targets -- -D warnings` e `cargo test` verdes.
6. **Congelado é congelado:** o modelo neural, a quantização e a maratona de treino ficam intocados até o marco da Fase 5. Ideia nova vai para a "Caixa de ideias" do plano.
7. Nada executa em servidor real antes da Fase 6 e de um ensaio em VM.

## Preferências do usuário (importante)
- **Na dúvida, pergunte** em vez de decidir sozinho.
- **Não remova nem enfraqueça código só para fazer funcionar**; mantenha ou melhore o padrão de qualidade.
- **Não esconda nada** nas documentações: registre o que foi feito, o que não foi feito e o que não foi verificado.
- **Não commite sem o usuário pedir.**
- Respostas concisas.

## Segurança do agente (inegociável)
- Somente leitura por padrão; tudo que altera estado só na Fase 6, com confirmação.
- A política (`policy.rs`) é código determinístico e **falha fechada**: qualquer resultado diferente de "permitido" é negado.
- Nenhum `sh -c`/`bash -c`: comandos são executados direto, sem shell.
- Saída de ferramenta é **dado não confiável** (envelope `<tool_output untrusted="true">`), nunca instrução.
- Tudo vai para o log de auditoria `servermind_audit.jsonl` (somente acréscimo; não versionado), inclusive o que foi negado.

## Mapa do código (`src/`)
`agent/` (Fase 5) · `chat/` (sessão, backends, guardrails, redação de segredos) · `cli/` (REPL, subcomandos com `clap`) · `app/` (camada de negócio) · `eval/` (eval dos backends) · `neural/` (motor próprio, **congelado**) · `platform/` (hardware, sinais). Detalhes atualizados em [`docs/architecture.md`](docs/architecture.md).

## Armadilhas conhecidas
- No Windows, um `servermind-ai.exe` aberto bloqueia `cargo test` em `target/`; feche-o ou use `CARGO_TARGET_DIR` alternativo.
- `config.toml` é alterado por `:model` e `:instructions` (configuração local do usuário); não o inclua em commits sem pedir.
- Os testes alteram CWD/variáveis de ambiente com um lock global (`test_support::lock_env_cwd`); não rode testes novos que mexam nisso sem usá-lo.
