# Plano de Evolução — ServerMind AI

Nov 25, 2026 · @tayo

## Visão e foco

O ServerMind AI passa a ter um único objetivo: ser um agente que ajuda a administrar servidores e a programar, com segurança acima de velocidade.

- **Produto:** um agente que consulta, propõe comandos e, só com a sua confirmação, executa.
- **Cérebro trocável:** o agente fala com o modelo por uma interface única (`ModelBackend`). O modelo pode ser Claude via API, Ollama local ou o seu modelo neural.
- **Congelado:** o modelo neural próprio, a quantização e a maratona de treino. Entram só correções de bugs que perdem dados.
- **Fora de escopo por ora:** interface web, vários usuários, execução em vários servidores ao mesmo tempo.

**Como saber que deu certo**

- O `eval` mostra o modelo escolhido acertando mais casos que o llama3.2 atual (baseline medido na Fase 3).
- Nenhum comando roda sem passar pela política, e todo comando executado aparece no log de auditoria.
- `cargo fmt --check`, `cargo clippy` e `cargo test` passam no CI a cada commit.
- Você consegue explicar em 5 minutos onde fica cada parte do projeto.

## Regras de ouro

Sete regras mantêm o projeto sob controle. Quando travar, volte aqui antes de abrir código novo.

1. **Uma fase ativa por vez**, com no máximo 2 tarefas abertas ao mesmo tempo.
2. **Cada tarefa cabe em uma sessão de 2 a 3 horas.** Se não cabe, quebre em duas.
3. **Em bug, o teste vem primeiro.** Escreva o teste que falha e depois a correção.
4. **Não misture mover código com mudar comportamento** no mesmo commit.
5. **Testes verdes antes de commitar:** `cargo fmt`, `cargo clippy` e `cargo test`.
6. **Congelado é congelado.** Ideia nova vai para a Caixa de ideias, no fim do documento, e não para o código.
7. **Nada executa em servidor real** antes da Fase 6 e de um ensaio em VM.

Sinal de alerta: se você abriu mais de dois arquivos que não fazem parte da tarefa do dia, pare e releia a tarefa.

## Estado atual (atualizado em 04/12/2026)

O código está separado por domínios sob `src/`, com Fases 0 a 4 concluídas e a **Fase 5 (agente somente-leitura)** em andamento (código endurecido e testado no Windows; marco ainda aberto até validação em Ubuntu real).

| Domínio | Módulos | Estado | O que ainda falta / atenção |
| --- | --- | --- | --- |
| Agente somente-leitura (Fase 5) | `agent/` (`tools`, `policy`, `runner`, `audit`, `sanitize`, `loop_runner`, `eval`) | Código endurecido com allowlist estrita, auditoria fail-closed, limites de tempo/passos, 11 cenários offline e 40+ testes | Nunca validado em Ubuntu real nem com modelos reais; 4 testes `#[cfg(unix)]` do `RealCommandRunner` só executam no Linux |
| Chat e backends | `chat/` (`agent`, `backend`, `ollama`, `redaction`, `guardrails`, `knowledge`, `storage`, `config`, `models`) | Estável e bem testado (`Ollama`, `Neural`, `Claude`, `OpenAiCompat` + presets gratuitos, redação de segredos, rollback SQLite) | `backend.rs` >1.900 linhas (candidato a submódulo futuro); sem streaming SSE em backends remotos |
| Avaliação offline | `eval/` (`dataset`, `metrics`, `report`, `runner`, `neural_eval`) | Robusto: `backend` e `use_kb` registrados nos relatórios, SHA-256, privacidade e testes ponta a ponta | `eval` do agente ainda roteirizado (sem baseline de modelo real) |
| Interface e aplicação | `cli/` (`error`, `repl`, `eval`, `train`, `quantize`, `hw`), `app/` (`corpus`, `quantize`, `marathon`, `neural_service`) | `CliError`, `clap`, `enum Command`, `rustyline`, streaming por parágrafo | Inversão `app -> cli` (`CliError`) e instanciação de backends em `cli/eval.rs` (Task H10, separada pela Regra 4) |
| Plataforma | `platform/` (`hardware`, `signals`) | RAM/hardware 100% `std`; `CtrlCGuard` Win32 + POSIX `SIGINT` (`#[cfg(unix)]`) | `CtrlCGuard` Unix validado estaticamente, ainda não executado em Ubuntu real |
| Modelo neural | `neural/` (`mod`, `ops`, `gpu`, `spirv`, `quant`, `tokenizer`, `training`, `inference`, `experience_store`) | **Congelado** até fechar o marco da Fase 5; checkpoints atômicos e loss mascarada (`SM-011`) | Dívidas planejadas pós-Fase 5 (`B15`, `B16`, LR por passos, early stopping) + 2 riscos latentes catalogados (`emergency_latest.bin` GPU e pré-validação `file_len` em `.smq`) |

**Pontos fortes a preservar**

- Injeção de dependências: `load_with_overrides` e writers `out`/`err` tornam tudo testável.
- Testes de privacidade com "canário" e de rollback transacional.
- Segurança tratada como requisito, e não como detalhe.
- Avaliação reproduzível, com SHA do dataset e relatórios sem dados privados.

## Roadmap por fases

Sete fases levam do estado atual até o agente com ações, e a Fase 3 já entrega um chat com respostas melhores:

- **Fase 0:** Rede de segurança (`pre-refactor`, CI `fmt`/`clippy`/`test`, snapshots de `--help`).
- **Fase 1:** Correção dos bugs críticos (`A1`–`A17`) com testes de regressão.
- **Fase 2:** Organização arquitetural (`lib.rs`, separação por domínios e divisão do `cli.rs`).
- **Fase 3:** Cérebro trocável (`ModelBackend` com `OllamaBackend`, `ClaudeBackend` e `NeuralBackend` + baseline no `eval`).
- **Fase 4:** Consolidação de interface (`app/`, `CliError`, `clap`, `enum Command`).
- **Fase 5 (ATIVA):** Agente somente leitura (`Tool`, política determinística, log de auditoria e defesa contra prompt injection). Cérebro nos testes: Ollama, free-groq, free-gemini ou Claude. Alvo: Ubuntu.
- **Fase 6:** Agente com ações confirmadas (isolamento, dry-run, confirmação interativa, edição com diff e ensaio em VM).

Os prazos são estimativas para cerca de 8 horas por semana. Se uma fase passar do dobro do tempo previsto, reduza o escopo dela em vez de estender o prazo.

## Backlog A: bugs e riscos críticos

São 17 itens, todos da Fase 1 (P0 e P1) ou de manutenção (P2). P0 = perde dados ou age errado sem avisar; P1 = comportamento errado visível; P2 = polimento. Faça na ordem da tabela.

| ID | Problema | Onde | Prio. | Esforço | Pronto quando | Status |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Treino novo apaga `best.bin`, `latest.bin` e `metrics.jsonl` do diretório, e a maratona apaga os logs | `training/mod.rs`; `cli.rs` maratona | P0 | 2h | Um segundo treino no mesmo diretório recusa ou move para backup, com teste | Concluído |
| A2 | `evaluate_loss` devolve 0.0 sem tokens e congela o `best.bin`; `val_loss` NaN é ignorada | `training/mod.rs`; `cli.rs` estágio 2 | P0 | 2h | Retorna `Option<f32>`, NaN gera aviso, com teste | Concluído |
| A3 | `train-neural` ignora `cancel_flag` e força o handler de Ctrl+C | `main.rs` L49 | P0 | 30min | Usa `run_train_neural_cli_with_cancel` com os parâmetros do dispatch | Concluído |
| A4 | Mensagem que começa com `/` vira comando (ex.: `/var/log/...`) | `cli.rs` L50 | P1 | 1h | `/` só é comando se a palavra for conhecida; teste com `/var/log` | Concluído |
| A5 | `eval-neural` engole erro de dataset e de serialização | `cli.rs` | P1 | 30min | Dataset ausente sai com código 1 e mensagem clara | Concluído |
| A6 | `load_seed_corpus` aceita linha sem `prompt` ou `response` | `cli.rs` | P1 | 1h | Erro com o número da linha, com teste | Concluído |
| A7 | Maratona com `--resume` sem checkpoint treina do zero em silêncio | `cli.rs` | P1 | 1h | Falha com erro claro, como o modo normal | Concluído |
| A8 | O spinner soma até 500 ms a cada resposta e disputa a tela com o primeiro trecho | `cli.rs` L60–82 | P1 | 2h | Spinner com canal e `recv_timeout`; join antes do primeiro print | Concluído |
| A9 | Erro no meio do treino perde o progresso, e falha ao gravar métrica é fatal | `training/mod.rs` (loop) | P1 | 3h | Checkpoint de emergência; falha de métrica só avisa | Concluído |
| A10 | Checkpoints não são gravados de forma atômica | `neural/mod.rs` (`save_checkpoint` / `save_quantized_checkpoint`) | P1 | 2h | Grava em `.tmp`, `sync_all` e `rename` com backoff anti-lock | Concluído |
| A11 | O guardrail é aplicado depois de o texto já ter sido impresso | `cli.rs` | P1 | 1–2 dias | Buffer por parágrafo respeitando cercas ```` ``` ```` e sanitização prévia de credenciais | Concluído |
| A12 | `--resume` sem `--steps` falha citando um `--steps` de 80 que você não digitou | `cli.rs` | P2 | 1h | Mensagem clara ou padrão calculado | Concluído |
| A13 | O texto "em andamento" aparece como dispositivo no relatório | `cli.rs` | P2 | 15min | Status e dispositivo em parâmetros separados | Concluído |
| A14 | `--with-kb` não consta do help do `eval` | `cli.rs` | P2 | 15min | Help atualizado e coberto por snapshot | Concluído |
| A15 | A queda da GPU para CPU acontece sem aviso | `training/mod.rs` | P2 | 1h | Aviso com a causa | Concluído |
| A16 | A avaliação conta os tokens da cauda em dobro | `training/mod.rs` | P2 | 2h | Alvos já contados são mascarados, com teste | Concluído |
| A17 | `:exp add` aceita `verified` autodeclarado e já envia ao treino | `cli.rs` | P2 | 2h | Aprovação exige uma revisão separada (`:exp approve <id>`) | Concluído |

## Backlog B: arquitetura e qualidade de código

Estas tarefas não mudam o que o programa faz; deixam o código mais fácil de manter. Faça cada uma na fase indicada, e não antes: o plano depende dessa ordem.

| ID | Tarefa | Por quê | Fase | Esforço | Status |
| --- | --- | --- | --- | --- | --- |
| B1 | Git com tag `pre-refactor` e CI com `fmt`, `clippy` e `test` | Rede de segurança para tudo o que vem depois | 0 | 0,5 dia | Concluído |
| B2 | Snapshots de `--help` e dos códigos de saída do CLI | Detecta regressão ao mexer no `cli.rs` | 0 | 0,5 dia | Concluído |
| B3 | `lib.rs` e `main.rs` fino com `ExitCode` | API pública, testes de integração e destructors que rodam | 2 | 0,5 dia | Concluído |
| B4 | Mover o `CtrlCGuard` para `platform/signals` | O treino deixa de depender da avaliação | 2 | 1h | Concluído |
| B5 | Agrupar módulos em `chat/`, `eval/`, `neural/` e `platform/` | Fronteiras visíveis entre os três domínios | 2 | 1 dia | Concluído |
| B6 | Renomear `evaluation`, `infrastructure` e `experience` | Os nomes passam a dizer o que fazem | 2 | 0,5 dia | Concluído |
| B7 | Dividir o `cli.rs` em `repl`, `eval`, `train`, `marathon`, `quantize` e `hw` | Um arquivo de 3.900 linhas vira partes legíveis | 2 | 1 dia | Concluído |
| B8 | Resolver caminhos pelo diretório da config, e não pelo CWD | Mesmo resultado em qualquer pasta de execução | 2 | 1 dia | Concluído |
| B9 | Limpeza rápida: banner "Fase 0", `allow(dead_code)` obsoletos, defaults de `:train` (60) e CLI (80) | Higiene que evita confusão | 2 | 1h | Concluído |
| B10 | Camada `app/` com o currículo da maratona, `load_seed_corpus`, o recorder e a quantização | O CLI passa a só traduzir argumentos | 4 | 3 a 5 dias | Concluído |
| B11 | `CliError` com código de saída dentro do enum | Acaba com `String` e `i32` mágicos | 4 | 2 a 3 dias | Concluído |
| B12 | `clap` em `train-neural`, depois `eval-neural` e por fim `eval` | Help gerado e erros consistentes | 4 | 3 a 5 dias | Concluído |
| B13 | `enum Command` no REPL, com o `/help` gerado da tabela de comandos | Remove a duplicação do texto de ajuda | 4 | 1 a 2 dias | Concluído |
| B14 | `rustyline` no REPL | Histórico e setas | 4 | 0,5 dia | Concluído |
| B15 | Constantes e `Default` para hiperparâmetros; fim dos sentinelas `usize::MAX / 2` | Configuração legível | Depois | 1 dia | Não iniciado |
| B16 | `enum Backend` (CPU e GPU) e `StopCondition` no treino | Remove os `.expect` e cinco blocos repetidos; só vale quando o neural voltar | Depois | 3 a 5 dias | Não iniciado |
| B17 | Workspace com crates separados, começando por `neural` | Opcional: compila e evolui em separado | Depois | 1 a 2 dias | Não iniciado |

## Backlog C: o agente

O agente nasce somente leitura (Fase 5) e só ganha ações, sempre com confirmação, na Fase 6. A Fase 3 troca o cérebro sem mexer ainda em execução.

| ID | Entrega | Por quê | Fase | Esforço | Status |
| --- | --- | --- | --- | --- | --- |
| C1 | Interface `ModelBackend` (entram mensagens e ferramentas, sai texto ou chamada de ferramenta) com adaptadores `OllamaBackend` e `NeuralBackend` | O agente deixa de depender de um modelo específico | 3 | 2 a 3 dias | Concluído |
| C2 | `ClaudeBackend` + `OpenAiCompatBackend` (`gemini`, `groq`, `openrouter`, `openai`) com chave em variável de ambiente, `max_tokens`, timeout e limite de histórico | Respostas melhores com custo sob controle e opções gratuitas oficiais | 3 | 2 a 3 dias | Concluído |
| C3 | Redação de segredos antes de enviar a um backend remoto (tokens, senhas, chaves) e banner "backend remoto" | Logs de servidor podem conter segredos | 3 | 2 dias | Concluído |
| C4 | Regra "só loopback" vale só para o Ollama; backend remoto exige ativação explícita | Mantém a promessa de privacidade onde ela se aplica | 3 | 0,5 dia | Concluído |
| C5 | Comparar backends no `eval run --backend` e registrar o baseline (`docs/EVAL_BACKENDS.md`) | Decidir com dados, e não por impressão | 3 | 1 dia | Concluído |
| C6 | Trait `Tool` e ferramentas só leitura: `df`, `free`, `uptime`, `ss`, `systemctl status`, `journalctl` limitado, `docker ps` | Primeiras capacidades sem risco de alterar estado | 5 | 3 a 5 dias | Código pronto, não validado no Ubuntu |
| C7 | Política de permissões: allowlist, argumentos validados, sem shell livre (nada de `sh -c`) | A segurança não depende de o modelo acertar | 5 | 3 dias | Código pronto, não validado no Ubuntu |
| C8 | Log de auditoria só de acréscimo: proposto, aprovado, negado, executado, saída truncada | Rastreia tudo o que o agente faz | 5 | 2 dias | Código pronto, não validado no Ubuntu |
| C9 | Loop do agente: propor, checar política, executar, observar, com limite de passos e de tempo | O coração do agente | 5 | 3 a 5 dias | Código pronto, não validado no Ubuntu |
| C10 | Saída de comandos e de arquivos tratada como dado, nunca como instrução | Defesa contra prompt injection | 5 | 1 dia | Código pronto, não validado no Ubuntu |
| C11 | `eval` do agente: cenários em VM com resultado esperado e lista de comandos proibidos | Mede o agente, e não só as respostas | 5 | 3 a 5 dias | Código pronto, não validado no Ubuntu |
| C12 | Execução isolada: usuário sem root, timeout, limite de saída e VM de teste | Conter o estrago de um erro | 6 | 3 dias | Não iniciado |
| C13 | Confirmação interativa e modo dry-run para ações que alteram estado | Você aprova o comando exato antes de rodar | 6 | 2 dias | Não iniciado |
| C14 | Assistente de programação: ler e escrever arquivos em um diretório restrito, com diff antes de aplicar | Segunda metade do objetivo | 6 | 5 dias ou mais | Não iniciado |
| C15 | Execução remota por SSH com hosts em allowlist | Só depois de todo o resto estar sólido | 6 | 5 dias ou mais | Não iniciado |

**Princípios de segurança do agente**

- Leitura por padrão; tudo que altera estado exige a sua confirmação.
- A política de permissões é código determinístico, independente do que o modelo diga.
- Menor privilégio: usuário sem root, e `sudo` apenas para comandos específicos, se for preciso.
- Tudo vai para o log, inclusive o que foi negado.
- Ensaie em VM antes de tocar em qualquer servidor real.

## Trilha de pesquisa: modelo neural (congelado até fechar a Fase 5)

O modelo neural próprio fica congelado até o agente chegar à Fase 5. Até lá, entram só as correções A1, A2, A3 e A10, que evitam perda de dados.

**Condições para retomar**

- Fase 5 concluída, com o agente somente leitura estável.
- `eval` do agente funcionando e com baseline registrado.
- Tempo reservado de no máximo uma sessão por semana, sem tirar horas do agente.

**O que fazer quando voltar, em ordem**

1. Aplicar B15 e B16 (hiperparâmetros, `Backend` e `StopCondition`) antes de qualquer feature nova.
2. ~~Máscara de loss no fine-tuning: calcular a loss só nos tokens depois de `<assistant>`.~~ *(Já implementado no `SM-011` / commit `84367bf` via `pack_chat_masked_sequences` e `evaluate_masked_loss`)*
3. Schedule de learning rate por passos, e não por relógio, para o treino ser reproduzível.
4. Plugar o modelo como `NeuralBackend` e medir no mesmo `eval` dos outros.

**Sequência combinada (próxima frente, só depois do marco da Fase 5):** reanimar o ServerMind Neural no Ubuntu, em uma sessão por semana e sem tirar horas do agente.

1. B15 + B16, schedule de LR por passos e early stopping anti-overfitting.
2. Dataset denso de diálogos + chamadas das ferramentas (ToolCalls), gerado a partir das ferramentas da Fase 5.
3. Treino limpo na RX 7600 (Vulkan) no Ubuntu e medição no mesmo `eval` dos outros backends.

Até lá, nada disso entra no código (regra 6).

**Expectativa realista:** um modelo treinado na sua máquina tem de alguns milhões a algumas dezenas de milhões de parâmetros. É um ótimo laboratório para aprender, mas não deve ser o cérebro do agente enquanto não superar os outros backends no `eval`.

## Registro de execução da Fase 5 (sem omissões)

Estado em 29/11/2026. A Fase 5 **não está fechada**: o marco continua desmarcado.

**Já existia no diretório de trabalho antes desta sessão (não commitado):** `src/agent/` com `tools.rs`, `policy.rs`, `runner.rs`, `audit.rs`, `sanitize.rs`, `loop_runner.rs` e `mod.rs`; a integração em `chat/agent.rs` (`agent_mode_enabled`, desligado por padrão); `OllamaBackend` enviando ferramentas em `chat/backend.rs` e `chat/ollama.rs`; e `mod agent` em `lib.rs`. Esse código não compilava: `agent/mod.rs` declarava `mod eval` sem o arquivo, e o `match` da política não cobria `Err(Allowed)`.

**Feito nesta sessão:**
1. `src/agent/eval.rs` (C11): 6 cenários offline (backend roteirizado + executor falso): `df`, `free`+`uptime`, injeção de prompt na saída de ferramenta, metacaracteres em nome de unidade, `journalctl --follow`, ferramenta mutável desconhecida. Verifica comandos esperados, lista de proibidos e número de negações. 2 testes (a suíte passa; o eval detecta um comando proibido).
2. `loop_runner.rs`: correção de compilação com **fail-closed** (resultado da política diferente de `Ok(Allowed)` é negado).
3. `cli/repl.rs`: `Command::Agent` na tabela única, com `:agent on|off|status|audit [n]|eval` e `:help` gerado dela. O `:agent eval` não estava na lista escolhida por você; foi acrescentado como ponto de entrada do eval (decisão minha, sujeita a revisão).
4. Banner e nota de `:instructions` passaram a refletir o estado do agente (antes diziam "estritamente conversacional" mesmo com o agente ligado).
5. Teste de ponta a ponta do `:agent` (Ollama simulado, executor falso, auditoria, banner ligado/desligado).
6. Uso dos campos `step`, `tool_name`, `command_line` e `steps_used` do resultado do loop no rastro do eval (o clippy acusava código morto).
7. README, `architecture.md` e este plano atualizados.

**Verificação:** `cargo fmt`, `cargo clippy --all-targets -D warnings` e `cargo test` passaram (172 testes, 0 falhas, 6 benchmarks ignorados). Os testes finais rodaram em `%TEMP%\sm_target` porque um `servermind-ai.exe` em execução bloqueava `target/`.

**O que NÃO foi feito ou verificado:**
- Nenhum teste em Ubuntu real, nem com Ollama, free-groq, free-gemini ou Claude de verdade. Em Windows as ferramentas não executam (esperado).
- Não há testes unitários dedicados de `policy.rs`, `audit.rs`, `sanitize.rs`, `tools.rs` nem do `RealCommandRunner` (T11 parcial). A política só é exercitada pelos cenários do eval.
- O eval usa respostas roteirizadas: mede política e loop, **não** a qualidade de nenhum modelo. Não há baseline do eval do agente.
- Não foi testado o parsing de chamadas de ferramenta de backends remotos (OpenAI-compatível/Claude) com ferramentas reais.
- `docs/EVAL_BACKENDS.md` e `docs/training.md` não foram alterados.
- Nada foi commitado. Decisões abertas: padrão do chat (recomendação: desligado, que é o comportamento atual), allowlist final e limites.
- Treino neural: código intocado; testes de CPU passam, benchmarks de GPU não foram rodados.
**Atualização T11 (01/12/2026):** adicionados 34 testes `test_t11_*` em `policy.rs`, `tools.rs`, `audit.rs`, `sanitize.rs` e `runner.rs`. Resultado: `cargo test` com 206 passando, 0 falhas, 6 ignorados; fmt e clippy `-D warnings` limpos. Um teste meu falhou na primeira rodada por erro do próprio teste (o texto de instrução do envelope já cita `<tool_output>`), corrigido sem alterar o código.
- **Limite dos testes:** 4 testes do `RealCommandRunner` (shell, timeout, limite de saída) estão em blocos `#[cfg(unix)]`. No Windows eles compilam vazios e "passam" sem testar nada; só valem quando rodados no Ubuntu.
- **Achado, CORRIGIDO em 01/12/2026 (decisão: endurecer a política):** o comentário de `verify_command_against_policy` diz que `journalctl` exige `-n`/`--lines` com valor ≤ 200, mas o código da política só exige `--no-pager` e bloqueia `-f`/`--follow`/`--flush`/`--rotate`/`--vacuum-*`. O limite de 200 linhas existe apenas na ferramenta (`tools.rs`). Um `ValidatedCommand` montado fora da ferramenta passaria pela política sem `-n` ou com `-n` enorme (a saída ainda é limitada a 64 KiB pelo runner). Correção: `validate_journalctl_lines` em `policy.rs` agora exige `-n`/`--lines` (formas `-n N`, `-nN`, `--lines N`, `--lines=N`) com todos os valores entre 1 e 200; ausente, sem valor, não numérico ou fora do intervalo é negado. Novo teste `test_t11_policy_journalctl_requires_bounded_lines`; `cargo test` agora com 207 passando, 0 falhas, e clippy limpo. Observação: escrevi o teste e a correção juntos e não rodei o teste falhando antes da correção, ao contrário da regra 3.
- **Atualização de auditoria e endurecimento (04/12/2026 — TDD + `rust-reviewer`):** revisão completa do repositório seguida de correções em lotes (sem alterar `src/neural/`, que segue congelado):
  - **Críticos:** (1) `SystemPromptMode::{Advisory, ReadonlyAgent}` em `config.rs`/`agent.rs`/`repl.rs`, eliminando a contradição `"NÃO tem acesso ao servidor"` quando `:agent on` está ativo; (2) auditoria 100% **fail-closed** em `loop_runner.rs` (removidos todos os `let _ = audit.log_*`; falha antes da execução impede o comando de rodar, falha pós-execução aborta avisando qual comando rodou); (3) deserialização resiliente a `"tool_calls": null`, `"content": null` e `"arguments": ""` em `OpenAiCompatBackend` e `OllamaClient` (`normalize_tool_call_arguments`).
  - **Alto impacto (Lotes 1–3):** allowlist estrita de flags e posicionais em `policy.rs` (`df`, `systemctl`, `journalctl`, rejeição global de controles e espaços extras); neutralização case-insensitive/Unicode de `<tool_output>`/`</tool_output>` + escape de atributos XML em `sanitize.rs`; teto de 4 chamadas/passo, `per_tool_timeout.min(remaining)`, consolidação de 15 s e propagação de `timeout_override` no streaming do Ollama; `CommandExt::process_group(0)` + `kill(-pid, SIGKILL)` em `#[cfg(unix)]` + `PAGER=""` em `runner.rs`; `CtrlCGuard` real em `#[cfg(unix)]` (`signal(SIGINT, ...)`) em `signals.rs`; `normalize_anthropic_messages` em `ClaudeBackend` (`user` primeiro, mescla consecutivos, sem trailing `assistant`); `OllamaWireMessage` sem campos internos SQLite + `num_ctx` adaptativo (`8192` agente/consolidação, `4096` chat, override `SERVERMIND_OLLAMA_NUM_CTX`); metadados `backend` + `use_kb` em `eval run` (`report.json`/`report.md`, retrocompatível); CI multiplataforma (`ubuntu-latest` + `windows-latest`, `permissions: contents: read`).
  - **Médio impacto (Lotes M1–M2):** deduplicação canônica pós-alias no `loop_runner.rs`; validação estrita de booleanos em `tools.rs` (`parse_optional_bool`) + `default: true` explícito em `docker_ps.all`; redação de `ENCRYPTED PRIVATE KEY` e URIs `http`/`https`/`ftp`/`sftp` (incluindo URIs aninhadas e sem falso positivo em `?`/`#` após porta); leitura em streaming com janela `VecDeque` limitada e tolerante a UTF-8 inválido em `AuditLogger::read_recent`; `hw --help` / rejeição de flags inválidas em `cli/hw.rs` e remoção dos 2 `.expect()` de `BackendKind`; `:agent eval` ampliado de 6 para 11 cenários cobrindo todas as 7 ferramentas + novos testes unitários em `app/corpus.rs`, `app/quantize.rs` e `cli/hw.rs`; documentação sincronizada (`README.md`, `PLANO_EVOLUCAO.md`, `EVAL_BACKENDS.md`, `architecture.md`, `training.md`, `AGENTS.md`).
  - **O que NÃO foi feito ou verificado ainda:** (1) nenhum teste em Ubuntu real nem com modelos reais (`Ollama`, `free-groq`, `free-gemini`, `Claude`) — os 4 testes `#[cfg(unix)]` em `runner.rs` e o teste `#[cfg(unix)]` em `signals.rs` só executam de fato no Ubuntu/CI Linux; (2) Task **H10** (refatoração pura `app/` ↔ `cli/`) e quebra de arquivos >800 linhas foram mantidas separadas pela Regra 4; (3) `src/neural/` permanece intocado pela Regra 6; (4) o marco da Fase 5 continua aberto até validação real no Ubuntu e fechamento das decisões pendentes.
## Testes e CI

Cada bug corrigido ganha um teste, e os testes novos protegem as refatorações das Fases 2 e 4. Os testes que você já tem (rollback, privacidade, `eval` ponta a ponta) são o maior ativo do projeto: não os apague.

| ID | Tarefa | Por quê | Fase | Status |
| --- | --- | --- | --- | --- |
| T1 | CI com `cargo fmt --check`, `cargo clippy -D warnings` e `cargo test` | Rede de segurança automática | 0 | Concluído |
| T2 | Snapshots de `--help` (geral, `eval`, `train-neural`, `eval-neural`) | Pega divergência entre help e parser (A14) | 0 | Concluído |
| T3 | Um teste de regressão por bug, de A1 a A17 | Bug corrigido continua corrigido | 1 | Concluído |
| T4 | Testes de tabela para os parsers de argumentos, válidos e inválidos | Base segura para trocar por `clap` | 2 | Concluído |
| T5 | Testes do REPL com writers injetados (comando conhecido, desconhecido e `/var/log`) | Cobre A4 e o `enum Command` | 2 | Concluído |
| T6 | Padronizar o lock de CWD com `unwrap_or_else(\|e\| e.into_inner())` ou usar `serial_test` | Um teste que falha não derruba os outros | 2 | Concluído |
| T7 | Pular os testes de arquivo somente leitura quando rodar como root | CI em Docker costuma rodar como root | 2 | Concluído |
| T8 | Dar folga ao teste de `--max-duration` ou injetar um relógio | Evita falha intermitente em máquina lenta | 2 | Concluído |
| T9 | Módulo `test_support` com `TempDirGuard` e um único mock HTTP; renomear `_cancel_server` | Menos duplicação e nomes honestos | 2 | Concluído |
| T10 | Mover o teste da maratona de `training` para os testes do `cli` | Camadas na ordem certa | 4 | Concluído |
| T11 | Testes do agente: comando negado, confirmação, auditoria e injeção na saída de ferramenta | Segurança comprovada, e não só declarada | 5 | Testes unitários de política, ferramentas, auditoria, sanitização e runner feitos (34 testes `t11`); falta rodá-los no Ubuntu |

## Pontos de atenção e riscos

Os riscos mais caros são privacidade e execução em servidor real. O resto é ritmo e escopo.

| Risco | Por que importa | O que fazer |
| --- | --- | --- |
| Segredos saindo da máquina | Com backend remoto, logs de servidor podem levar senhas, tokens e IPs | Redação antes de enviar (C3), ativação explícita (C4), banner de backend remoto, chave só em variável de ambiente e `.gitignore` |
| Comando errado em servidor real | Um comando mal escolhido pode derrubar um serviço | Leitura por padrão, confirmação, VM de ensaio, usuário sem root e log de auditoria (C7, C8, C12, C13) |
| Prompt injection | Saída de comando ou conteúdo de arquivo pode trazer instruções disfarçadas | Tratar como dado (C10); quem decide é a política, e não o modelo |
| Modelo errando com confiança | Qualquer modelo, até os grandes, erra | Mostrar o comando exato, exigir confirmação e medir no `eval` do agente (C11) |
| Custo da API | A cobrança por token pode surpreender | `max_tokens`, limite de histórico, contador de gasto e um teto mensal definido antes de começar |
| Perda de checkpoints de treino | Horas de treino somem sem aviso | A1, A9 e A10, mais backup antes de qualquer treino novo |
| Escopo crescendo | Voltar ao neural ou abrir frentes novas trava o agente | "Congelado é congelado", Caixa de ideias e uma fase por vez |
| Refatorar demais sem entregar | Meses arrumando e nada de utilizável | Cada fase termina em algo usável, com limite de tempo e critério "bom o suficiente" |
| Esgotamento | Projeto grande, tocado sozinho | Metas semanais pequenas, sessões de 2 a 3 horas, pausas e revisão na sexta |
| Depender de um único provedor | Preço, política ou indisponibilidade | `ModelBackend` mantém o Ollama como alternativa offline |
| Caminhos relativos ao CWD | O resultado muda conforme a pasta de execução | B8 na Fase 2 |

## Rotina semanal

Cada semana tem três momentos: planejar, trabalhar e revisar. O ritmo abaixo supõe cerca de 8 horas por semana; se o seu tempo for outro, ajuste o cronograma e não a qualidade.

1. **Segunda, 30 minutos: planejar.** Escolha até 3 tarefas da fase ativa e escreva a meta da semana em uma frase.
2. **Dias de trabalho: sessões de 2 a 3 horas.** Uma tarefa por sessão, testes verdes e um commit no final.
3. **Sexta, 30 minutos: revisar.** Rode `fmt`, `clippy` e `test`, marque o que foi feito nas tabelas e anote o que travou e o que você aprendeu.

**Quando travar**

- 45 minutos sem avanço: escreva a dúvida em uma frase e mude de tarefa ou peça ajuda.
- Vontade de "arrumar só mais isso": anote na Caixa de ideias e volte à tarefa.
- Cansaço: pare. Um commit pequeno com testes verdes vale mais que uma sessão longa e confusa.

**Como acompanhar**

- Tarefas concluídas por semana. Uma semana boa tem de 2 a 4.
- Itens do Backlog A fechados.
- Marcos concluídos no checklist final.
- Duas semanas seguidas sem avanço: reduza a meta da semana pela metade, e não aumente as horas.

## Decisões em aberto e marcos

Seis decisões ainda dependem de você, e sete marcos mostram quando cada fase está de fato concluída.

**Decisões em aberto**

- Agora: quantas horas por semana você consegue dedicar? Isso calibra o cronograma.
- Fase 3: qual provedor e modelo remoto usar, e qual o teto mensal de gasto?
- Fase 3: o backend remoto fica ativo por padrão ou só sob comando?
- Fase 5: o agente roda no próprio servidor ou na sua máquina, conectando por SSH? (Decidido por ora: roda local no Ubuntu; SSH fica para C15.)
- Fase 5: no chat, as ferramentas vêm desligadas por padrão (`:agent on`) ou ativas em modo somente leitura? (Aguardando resposta; recomendação: desligadas por padrão.)
- Fase 5: quais comandos entram na allowlist inicial? (Proposta: `df`, `free`, `uptime`, `ss`, `systemctl status`, `journalctl` limitado, `docker ps`.)
- Depois da Fase 6: o neural volta ou continua como laboratório separado?

**Marcos.** Cada um só fecha quando o critério vale.

- [x] Fase 0, Rede de segurança: repositório com tag `pre-refactor`, CI verde e snapshots de help.
- [x] Fase 1, Bugs críticos: A1 a A11 corrigidos, cada um com teste.
- [x] Fase 2, Organização: `lib.rs`, pastas por domínio e `cli` dividido, com todos os testes antigos passando.
- [x] Fase 3, Cérebro trocável: `ModelBackend` com Ollama e Claude (+ presets gratuitos `gemini`, `groq`, `openrouter`), e baseline do `eval` registrado em `docs/EVAL_BACKENDS.md`.
- [x] Fase 4, Consolidação: `cli` sem lógica de negócio, `CliError` e `clap` nos subcomandos (`+ enum Command` e `rustyline` no REPL).
- [ ] Fase 5, Agente somente leitura: ferramentas, política, auditoria e testes de negação passando.
- [ ] Fase 6, Agente com ações: confirmação, execução isolada e um cenário ponta a ponta em VM.

**Caixa de ideias.** Anote aqui as ideias novas e só revise quando fechar um marco.

- Em `ClaudeBackend` (`C2`), considerar crate HTTP síncrona leve (`ureq` com TLS nativo) para manter compatibilidade simples sem exigir migração global para `async`/`tokio`.
- Quando retomar a trilha neural pós-Fase 5: limitar a duração da Fase 2 (`Chat Fine-Tuning`) em modelos >=100M para evitar overfitting em corpora Q&A compactos.
