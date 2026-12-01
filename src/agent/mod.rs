//! Domínio do Agente Somente-Leitura (Fase 5 — `C6` a `C11` + `T11`).
//!
//! Princípios inegociáveis de segurança:
//! 1. **Somente leitura por padrão** e ativado explicitamente pelo operador via `:agent on`.
//! 2. **Política determinística em código (`policy`)**: allowlist fechada de binários, validação
//!    estrita de argumentos sem shell (`sh -c`, `bash -c`, `cmd /c` ou `powershell -Command` jamais são invocados).
//! 3. **Auditoria de acréscimo (`audit`)**: toda ação proposta, aprovada, negada ou executada é
//!    registrada em JSONL com saída truncada e segredos redigidos.
//! 4. **Defesa contra *prompt injection* (`sanitize`)**: saídas de ferramentas são envelopadas
//!    como dados não confiáveis (`<tool_output untrusted="true">`) e jamais interpretadas como instruções.

pub(crate) mod audit;
pub(crate) mod eval;
pub(crate) mod loop_runner;
pub(crate) mod policy;
pub(crate) mod runner;
pub(crate) mod sanitize;
pub(crate) mod tools;
