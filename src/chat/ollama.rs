use crate::chat::backend::{BackendResponse, ToolCall, ToolSpec};
use crate::chat::config::AppConfig;
use crate::chat::models::{Message, OllamaHealth};
use reqwest::blocking::Client;
use reqwest::redirect::Policy;
use reqwest::{StatusCode, Url};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::net::ToSocketAddrs;
use std::time::Duration;

const MAX_DIAGNOSTIC_CHARS: usize = 160;

/// Janela de contexto padrão do Ollama no chat consultivo (streaming).
pub const DEFAULT_OLLAMA_CHAT_NUM_CTX: usize = 4096;
/// Janela de contexto padrão do Ollama no modo agente (com ferramentas e saídas de diagnóstico).
pub const DEFAULT_OLLAMA_AGENT_NUM_CTX: usize = 8192;
/// Limites aceitos para override explícito via `SERVERMIND_OLLAMA_NUM_CTX`.
pub const MIN_OLLAMA_NUM_CTX: usize = 1024;
pub const MAX_OLLAMA_NUM_CTX: usize = 65_536;
pub const ENV_OLLAMA_NUM_CTX: &str = "SERVERMIND_OLLAMA_NUM_CTX";

/// Cliente HTTP síncrono para comunicação exclusiva com a API local do Ollama.
#[derive(Clone)]
pub struct OllamaClient {
    base_url: String,
    timeout_secs: u64,
    client: Client,
}

#[derive(Debug, Serialize)]
struct ChatOptions {
    num_ctx: usize,
}

#[derive(Debug, Serialize)]
struct OllamaFunctionDef<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a serde_json::Value,
}

#[derive(Debug, Serialize)]
struct OllamaToolDef<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: OllamaFunctionDef<'a>,
}

#[derive(Debug, Serialize)]
struct OllamaWireMessage<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<OllamaWireMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<OllamaToolDef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<ChatOptions>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    #[serde(default)]
    model: Option<String>,
    message: Option<ChatMessagePayload>,
    error: Option<String>,
    #[serde(default)]
    done: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct OllamaToolCallFunction {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct OllamaToolCallPayload {
    function: OllamaToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct ChatMessagePayload {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<OllamaToolCallPayload>>,
}

/// Detalhes técnicos opcionais reportados pelo endpoint `/api/tags` do Ollama.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaModelDetails {
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub parameter_size: Option<String>,
    #[serde(default)]
    pub quantization_level: Option<String>,
}

/// Metadados de um modelo instalado conforme retornado por `/api/tags` no Ollama local.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledModelInfo {
    pub name: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub modified_at: Option<String>,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub digest: Option<String>,
    #[serde(default)]
    pub details: Option<OllamaModelDetails>,
}

/// Resultado estruturado de uma chamada a `/api/chat`, distinguindo sucesso,
/// resposta vazia, timeout e erro técnico/conectividade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OllamaChatOutcome {
    Succeeded {
        content: String,
        reported_model: Option<String>,
    },
    EmptyResponse {
        reported_model: Option<String>,
    },
    Timeout {
        message: String,
    },
    Error {
        message: String,
        is_connectivity_error: bool,
    },
}

#[derive(Debug, Deserialize)]
struct TagsResponse {
    models: Option<Vec<InstalledModelInfo>>,
}

#[derive(Debug, Deserialize)]
struct ErrorPayload {
    error: Option<String>,
}

impl OllamaClient {
    pub fn new(base_url: String, timeout_secs: u64) -> Result<Self, String> {
        if timeout_secs == 0 {
            return Err(
                "Tempo limite inválido (0 segundos) ao inicializar o cliente do Ollama.\n\
                 Como resolver: configure 'request_timeout_secs' em 'config.toml' ou 'SERVERMIND_TIMEOUT_SECS' com um valor inteiro positivo (ex: 120)."
                    .to_string(),
            );
        }

        AppConfig::validate_local_url(&base_url)?;
        let normalized_url = base_url.trim().trim_end_matches('/').to_string();
        Self::verify_loopback_resolution(&normalized_url)?;

        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .no_proxy()
            .redirect(Policy::none())
            .build()
            .map_err(|e| {
                format!(
                    "Falha ao inicializar o cliente HTTP local para o Ollama.\n\
                     Detalhe técnico: {}\n\
                     Como resolver: verifique as configurações locais de rede do sistema operacional.",
                    Self::sanitize_diagnostic(&e.to_string())
                )
            })?;

        Ok(Self {
            base_url: normalized_url,
            timeout_secs,
            client,
        })
    }

    /// Retorna o endereço base normalizado do endpoint local do Ollama.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Garante que o host configurado (especialmente `localhost`) resolva exclusivamente
    /// para endereços IP de loopback (`127.0.0.0/8` ou `::1`) no resolvedor do sistema operacional.
    pub fn verify_loopback_resolution(base_url: &str) -> Result<(), String> {
        let parsed = Url::parse(base_url).map_err(|e| {
            format!(
                "URL do Ollama inválida ('{}'): {}",
                base_url,
                Self::sanitize_diagnostic(&e.to_string())
            )
        })?;

        let host = parsed.host_str().unwrap_or("");
        let port = parsed.port_or_known_default().unwrap_or(11434);

        if host.eq_ignore_ascii_case("localhost") {
            let addrs: Vec<_> = ("localhost", port)
                .to_socket_addrs()
                .map_err(|e| {
                    format!(
                        "Não foi possível resolver o endereço 'localhost:{}' no sistema operacional.\n\
                         Detalhe técnico: {}\n\
                         Como resolver: use diretamente o IP de loopback 'http://127.0.0.1:{}' em 'config.toml' ou SERVERMIND_OLLAMA_URL.",
                        port,
                        Self::sanitize_diagnostic(&e.to_string()),
                        port
                    )
                })?
                .collect();

            if addrs.is_empty() {
                return Err(format!(
                    "O nome 'localhost' não retornou nenhum endereço IP local ao resolver a porta {}.\n\
                     Como resolver: configure 'ollama_url = \"http://127.0.0.1:{}\"' em 'config.toml'.",
                    port, port
                ));
            }

            if !addrs.iter().all(|addr| addr.ip().is_loopback()) {
                return Err(
                    "Política de privacidade local violada: o nome 'localhost' resolveu para um endereço IP que não é de loopback no sistema.\n\
                     Como resolver: verifique o arquivo 'hosts' do sistema ou use diretamente 'http://127.0.0.1:11434' em 'config.toml'."
                        .to_string(),
                );
            }
        }

        Ok(())
    }

    /// Consulta o endpoint `/api/tags` do Ollama local e retorna os metadados completos dos modelos instalados.
    pub fn list_installed_model_details(&self) -> Result<Vec<InstalledModelInfo>, String> {
        Self::verify_loopback_resolution(&self.base_url)?;
        let url = format!("{}/api/tags", self.base_url);
        let response = self
            .client
            .get(&url)
            .send()
            .map_err(|err| self.format_connection_error(&err))?;

        let status = response.status();
        if status.is_redirection() {
            return Err(format!(
                "O endpoint '{}' retornou um redirecionamento HTTP ({}), que foi bloqueado por segurança.\n\
                 O SERVERMIND AI não segue redirecionamentos para proteger seus dados locais.\n\
                 Como resolver: confirme se 'ollama_url' aponta diretamente para a porta local do Ollama (ex: http://127.0.0.1:11434).",
                url, status
            ));
        }

        if !status.is_success() {
            return Err(format!(
                "O endpoint '{}' respondeu com status HTTP inesperado ({}).\n\
                 Causa provável: outro serviço pode estar ocupando esta porta ou o serviço local do Ollama não está pronto.\n\
                 Como resolver: verifique se o Ollama está em execução (`ollama serve`) e se 'ollama_url' está correta.",
                url, status
            ));
        }

        let tags: TagsResponse = response.json().map_err(|err| {
            format!(
                "O serviço em '{}' respondeu, mas não retornou um JSON válido do Ollama.\n\
                 Detalhe técnico: {}\n\
                 Como resolver: confirme se a porta configurada pertence realmente ao serviço Ollama.",
                url,
                Self::sanitize_diagnostic(&err.to_string())
            )
        })?;

        Ok(tags.models.unwrap_or_default())
    }

    /// Consulta o endpoint `/api/tags` do Ollama local e retorna a lista de nomes dos modelos instalados.
    pub fn list_installed_models(&self) -> Result<Vec<String>, String> {
        let details = self.list_installed_model_details()?;
        Ok(details.into_iter().map(|m| m.name).collect())
    }

    /// Verifica se o serviço Ollama está respondendo em `/api/tags` e se o modelo configurado está instalado.
    pub fn check_health(&self, target_model: &str) -> OllamaHealth {
        let available_models = match self.list_installed_models() {
            Ok(models) => models,
            Err(err_msg) => {
                return OllamaHealth {
                    server_reachable: false,
                    model_installed: false,
                    available_models: Vec::new(),
                    error_message: Some(err_msg),
                };
            }
        };

        if available_models.is_empty() {
            return OllamaHealth {
                server_reachable: true,
                model_installed: false,
                available_models,
                error_message: Some(format!(
                    "O Ollama está ativo em '{}', mas NENHUM modelo está instalado localmente.\n\
                     O SERVERMIND AI não baixa modelos automaticamente.\n\
                     Como resolver:\n\
                     1. Instale um modelo manualmente em outro terminal: ollama pull {}\n\
                     2. Depois, execute `:models` (ou `/modelos`) para listar e selecionar o modelo instalado.",
                    self.base_url, target_model
                )),
            };
        }

        let model_installed =
            Self::resolve_installed_model(target_model, &available_models).is_some();

        let error_message = if !model_installed {
            let installed_list = available_models.join(", ");
            Some(format!(
                "O modelo ativo '{}' não foi encontrado no Ollama local.\n\
                 Modelos instalados detectados: {}.\n\
                 Como resolver:\n\
                 1. Use `:models` ou `:model <nome>` para alternar para um dos modelos já instalados.\n\
                 2. Ou baixe manualmente este modelo em outro terminal executando: ollama pull {}",
                target_model, installed_list, target_model
            ))
        } else {
            None
        };

        OllamaHealth {
            server_reachable: true,
            model_installed,
            available_models,
            error_message,
        }
    }

    fn resolve_num_ctx_from_var(
        env_var: Result<String, std::env::VarError>,
        stream: bool,
        use_agent_ctx: bool,
    ) -> Result<Option<ChatOptions>, String> {
        match env_var {
            Ok(raw) if !raw.trim().is_empty() => {
                let trimmed = raw.trim();
                let parsed = if trimmed.bytes().all(|b| b.is_ascii_digit()) {
                    trimmed.parse::<usize>().ok()
                } else {
                    None
                };
                match parsed {
                    Some(v) if (MIN_OLLAMA_NUM_CTX..=MAX_OLLAMA_NUM_CTX).contains(&v) => {
                        Ok(Some(ChatOptions { num_ctx: v }))
                    }
                    _ => Err(format!(
                        "Valor inválido para '{}': '{}'. Informe um inteiro entre {} e {}.",
                        ENV_OLLAMA_NUM_CTX, trimmed, MIN_OLLAMA_NUM_CTX, MAX_OLLAMA_NUM_CTX
                    )),
                }
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => {
                if use_agent_ctx {
                    Ok(Some(ChatOptions {
                        num_ctx: DEFAULT_OLLAMA_AGENT_NUM_CTX,
                    }))
                } else if stream {
                    Ok(Some(ChatOptions {
                        num_ctx: DEFAULT_OLLAMA_CHAT_NUM_CTX,
                    }))
                } else {
                    Ok(None)
                }
            }
            Err(std::env::VarError::NotUnicode(_)) => Err(format!(
                "A variável de ambiente '{}' contém texto não-UTF-8 inválido.",
                ENV_OLLAMA_NUM_CTX
            )),
        }
    }

    fn resolve_num_ctx_options(
        stream: bool,
        use_agent_ctx: bool,
    ) -> Result<Option<ChatOptions>, String> {
        Self::resolve_num_ctx_from_var(std::env::var(ENV_OLLAMA_NUM_CTX), stream, use_agent_ctx)
    }

    fn post_chat_request(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[ToolSpec],
        stream: bool,
        timeout_override: Option<Duration>,
    ) -> Result<reqwest::blocking::Response, OllamaChatOutcome> {
        if let Err(err_msg) = Self::verify_loopback_resolution(&self.base_url) {
            return Err(OllamaChatOutcome::Error {
                message: err_msg,
                is_connectivity_error: true,
            });
        }

        // Mantém 8192 tanto nos passos com ferramentas quanto na consolidação final do agente
        // (que envia `tools: &[]`, mas carrega blocos `<tool_output ...>` no histórico),
        // evitando truncamento e realocação de KV-cache no Ollama.
        let use_agent_ctx = !tools.is_empty()
            || messages
                .iter()
                .any(|m| m.content.contains("<tool_output untrusted=\"true\""));
        let options = Self::resolve_num_ctx_options(stream, use_agent_ctx).map_err(|msg| {
            OllamaChatOutcome::Error {
                message: msg,
                is_connectivity_error: false,
            }
        })?;

        let url = format!("{}/api/chat", self.base_url);
        let wire_messages: Vec<OllamaWireMessage<'_>> = messages
            .iter()
            .map(|m| OllamaWireMessage {
                role: m.role.as_str(),
                content: &m.content,
            })
            .collect();
        let wire_tools: Vec<OllamaToolDef<'_>> = tools
            .iter()
            .map(|t| OllamaToolDef {
                kind: "function",
                function: OllamaFunctionDef {
                    name: &t.name,
                    description: &t.description,
                    parameters: &t.input_schema,
                },
            })
            .collect();
        let payload = ChatRequest {
            model,
            messages: wire_messages,
            stream,
            tools: wire_tools,
            keep_alive: if stream { Some("15m") } else { None },
            options,
        };

        let effective_timeout =
            timeout_override.unwrap_or_else(|| Duration::from_secs(self.timeout_secs));
        let effective_secs = effective_timeout.as_secs().max(1);

        let response = match self
            .client
            .post(&url)
            .timeout(effective_timeout)
            .json(&payload)
            .send()
        {
            Ok(resp) => resp,
            Err(err) => {
                if err.is_timeout() {
                    return Err(OllamaChatOutcome::Timeout {
                        message: self.format_timeout_error(effective_secs),
                    });
                }
                return Err(OllamaChatOutcome::Error {
                    message: self.format_connection_error(&err),
                    is_connectivity_error: true,
                });
            }
        };

        let status = response.status();
        if status.is_redirection() {
            return Err(OllamaChatOutcome::Error {
                message: format!(
                    "O endpoint '{}' retornou um redirecionamento HTTP ({}), que foi bloqueado por segurança.\n\
                     Como resolver: confirme se 'ollama_url' aponta diretamente para o serviço local do Ollama.",
                    url, status
                ),
                is_connectivity_error: true,
            });
        }

        if status == StatusCode::NOT_FOUND {
            let body_err = response
                .json::<ErrorPayload>()
                .ok()
                .and_then(|p| p.error)
                .map(|e| Self::sanitize_diagnostic(&e))
                .unwrap_or_default();

            return Err(OllamaChatOutcome::Error {
                message: format!(
                    "Modelo '{}' não está instalado ou o endpoint não foi encontrado no Ollama (HTTP 404{}).\n\
                     O SERVERMIND AI não baixa modelos automaticamente.\n\
                     Como resolver:\n\
                     1. Digite `:models` para ver os modelos instalados e escolher um disponível.\n\
                     2. Ou instale este modelo manualmente em outro terminal com: ollama pull {}",
                    model,
                    if body_err.is_empty() {
                        String::new()
                    } else {
                        format!(": {}", body_err)
                    },
                    model
                ),
                is_connectivity_error: false,
            });
        }

        if !status.is_success() {
            let safe_detail = response
                .json::<ErrorPayload>()
                .ok()
                .and_then(|p| p.error)
                .map(|e| Self::sanitize_diagnostic(&e))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "sem detalhes JSON adicionais do serviço".to_string());

            return Err(OllamaChatOutcome::Error {
                message: format!(
                    "O Ollama retornou status HTTP inesperado ({}) ao processar a solicitação.\n\
                     Detalhe técnico: {}\n\
                     Como resolver: verifique com `:status` ou `:models` se o modelo '{}' está disponível e se há memória suficiente.",
                    status, safe_detail, model
                ),
                is_connectivity_error: status.is_server_error(),
            });
        }

        Ok(response)
    }

    /// Envia mensagens a `/api/chat` com timeout específico opcional e retorna classificação estruturada.
    pub fn send_chat_with_timeout(
        &self,
        model: &str,
        messages: &[Message],
        timeout_override: Option<Duration>,
    ) -> OllamaChatOutcome {
        let response = match self.post_chat_request(model, messages, &[], false, timeout_override) {
            Ok(resp) => resp,
            Err(outcome) => return outcome,
        };

        let url = format!("{}/api/chat", self.base_url);
        let chat_resp: ChatResponse = match response.json() {
            Ok(parsed) => parsed,
            Err(e) => {
                return OllamaChatOutcome::Error {
                    message: format!(
                        "O serviço em '{}' respondeu com formato JSON inválido ou inesperado.\n\
                         Detalhe técnico: {}\n\
                         Como resolver: verifique se o serviço Ollama está atualizado e operando normalmente (`:status`).",
                        url,
                        Self::sanitize_diagnostic(&e.to_string())
                    ),
                    is_connectivity_error: true,
                };
            }
        };

        if let Some(err_msg) = chat_resp.error {
            let clean_err = Self::sanitize_diagnostic(&err_msg);
            return OllamaChatOutcome::Error {
                message: format!(
                    "O Ollama reportou um erro ao executar o modelo '{}': {}\n\
                     Como resolver: execute `:status` ou `:models` para verificar os modelos instalados.",
                    model, clean_err
                ),
                is_connectivity_error: false,
            };
        }

        let reported_model = chat_resp
            .model
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty());

        match chat_resp
            .message
            .and_then(|m| m.content)
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
        {
            Some(content) => OllamaChatOutcome::Succeeded {
                content,
                reported_model,
            },
            None => OllamaChatOutcome::EmptyResponse { reported_model },
        }
    }

    /// Envia requisição com ferramentas (`tools`) ao `/api/chat` do Ollama (`C6`/`C9` — Fase 5),
    /// retornando `BackendResponse::ToolCalls` ou `BackendResponse::Text`.
    pub fn send_chat_with_tools(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[ToolSpec],
        timeout_override: Option<Duration>,
    ) -> Result<BackendResponse, String> {
        let response = match self.post_chat_request(model, messages, tools, false, timeout_override)
        {
            Ok(resp) => resp,
            Err(OllamaChatOutcome::Timeout { message })
            | Err(OllamaChatOutcome::Error { message, .. }) => return Err(message),
            Err(_) => {
                return Err("Estado inesperado ao enviar ferramentas para o Ollama.".to_string())
            }
        };

        let url = format!("{}/api/chat", self.base_url);
        let chat_resp: ChatResponse = response.json().map_err(|e| {
            format!(
                "O serviço em '{}' respondeu com formato JSON inválido ao avaliar ferramentas.\nDetalhe técnico: {}",
                url,
                Self::sanitize_diagnostic(&e.to_string())
            )
        })?;

        if let Some(err_msg) = chat_resp.error {
            return Err(format!(
                "O Ollama reportou um erro ao executar '{}' com ferramentas: {}",
                model,
                Self::sanitize_diagnostic(&err_msg)
            ));
        }

        let Some(msg) = chat_resp.message else {
            return Err(format!(
                "O modelo '{}' no Ollama respondeu sem payload de mensagem.",
                model
            ));
        };

        let text = msg.content.unwrap_or_default().trim().to_string();
        let tool_calls = msg.tool_calls.unwrap_or_default();
        if !tool_calls.is_empty() {
            let calls = tool_calls
                .into_iter()
                .enumerate()
                .map(|(i, tc)| ToolCall {
                    id: format!("ollama_call_{}", i + 1),
                    name: tc.function.name,
                    arguments: crate::chat::backend::normalize_tool_call_arguments(
                        tc.function.arguments,
                    ),
                })
                .collect();
            return Ok(BackendResponse::ToolCalls {
                assistant_text: if text.is_empty() { None } else { Some(text) },
                calls,
            });
        }

        if text.is_empty() {
            return Err(format!(
                "O modelo '{}' no Ollama respondeu sem conteúdo nem chamadas de ferramenta.",
                model
            ));
        }
        Ok(BackendResponse::Text(text))
    }

    /// Envia o histórico da conversa ao endpoint `/api/chat` com `stream: true` e suporte opcional
    /// a `timeout_override` (usado, por exemplo, na consolidação final do agente para respeitar o teto de 15s),
    /// entregando cada fragmento de texto incrementalmente via `on_chunk` e retornando a resposta completa.
    pub fn send_chat_streaming<F>(
        &self,
        model: &str,
        messages: &[Message],
        timeout_override: Option<Duration>,
        mut on_chunk: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        let effective_timeout_secs = timeout_override
            .map(|d| d.as_secs().max(1))
            .unwrap_or_else(|| self.timeout_secs.max(1));
        let response = match self.post_chat_request(model, messages, &[], true, timeout_override) {
            Ok(resp) => resp,
            Err(OllamaChatOutcome::Timeout { message })
            | Err(OllamaChatOutcome::Error { message, .. }) => return Err(message),
            Err(OllamaChatOutcome::EmptyResponse { .. })
            | Err(OllamaChatOutcome::Succeeded { .. }) => {
                return Err("Estado inesperado ao iniciar streaming com o Ollama.".to_string());
            }
        };

        let mut reader = BufReader::new(response);
        let mut line = String::new();
        let mut full_content = String::new();

        loop {
            line.clear();
            let bytes = reader.read_line(&mut line).map_err(|err| {
                if err.kind() == std::io::ErrorKind::TimedOut {
                    self.format_timeout_error(effective_timeout_secs)
                } else {
                    format!(
                        "Falha ao ler fluxo de resposta (streaming) do Ollama: {}\n\
                         Como resolver: verifique `:status` e tente novamente.",
                        Self::sanitize_diagnostic(&err.to_string())
                    )
                }
            })?;
            if bytes == 0 {
                break;
            }
            let trimmed_line = line.trim();
            if trimmed_line.is_empty() {
                continue;
            }

            let chunk: ChatResponse = serde_json::from_str(trimmed_line).map_err(|e| {
                format!(
                    "O serviço em '{}' enviou um fragmento JSON inválido no streaming.\n\
                     Detalhe técnico: {}\n\
                     Como resolver: verifique se o serviço Ollama está atualizado (`:status`).",
                    self.base_url,
                    Self::sanitize_diagnostic(&e.to_string())
                )
            })?;

            if let Some(err_msg) = chunk.error {
                let clean_err = Self::sanitize_diagnostic(&err_msg);
                return Err(format!(
                    "O Ollama reportou um erro ao executar o modelo '{}': {}\n\
                     Como resolver: execute `:status` ou `:models` para verificar os modelos instalados.",
                    model, clean_err
                ));
            }

            if let Some(content) = chunk.message.and_then(|m| m.content) {
                if !content.is_empty() {
                    on_chunk(&content);
                    full_content.push_str(&content);
                }
            }

            if chunk.done == Some(true) {
                break;
            }
        }

        let final_trimmed = full_content.trim().to_string();
        if final_trimmed.is_empty() {
            return Err(format!(
                "O modelo '{}' no Ollama respondeu sem conteúdo de mensagem (resposta vazia).\n\
                 Como resolver: tente reenviar sua mensagem, consulte `:status` ou selecione outro modelo com `:models`.",
                model
            ));
        }

        Ok(final_trimmed)
    }

    /// Resolve a seleção do usuário (por índice numérico `1..=N` ou por nome/tag) contra a lista
    /// de modelos efetivamente instalados no Ollama local.
    pub fn resolve_installed_model(selection: &str, available: &[String]) -> Option<String> {
        let trimmed = selection.trim();
        if trimmed.is_empty() {
            return None;
        }

        // 1. Permite selecionar pelo índice numérico exibido em `:models` (1..=N)
        if let Ok(index) = trimmed.parse::<usize>() {
            if index >= 1 && index <= available.len() {
                return Some(available[index - 1].clone());
            }
        }

        let target_norm = trimmed.to_lowercase();
        let target_with_latest = if target_norm.contains(':') {
            target_norm.clone()
        } else {
            format!("{}:latest", target_norm)
        };

        // 2. Busca correspondência exata ou tag `:latest`
        for item in available {
            let cand = item.trim().to_lowercase();
            if cand == target_norm || cand == target_with_latest {
                return Some(item.clone());
            }
        }

        // 3. Se o usuário digitou apenas o prefixo antes de `:` (ex: "qwen2.5") e há um modelo correspondente
        if !target_norm.contains(':') {
            for item in available {
                let cand = item.trim().to_lowercase();
                if let Some((base, _tag)) = cand.split_once(':') {
                    if base == target_norm {
                        return Some(item.clone());
                    }
                }
            }
        }

        None
    }

    /// Resolve a seleção do usuário contra a lista de metadados de modelos instalados.
    pub fn resolve_installed_model_detail<'a>(
        selection: &str,
        available: &'a [InstalledModelInfo],
    ) -> Option<&'a InstalledModelInfo> {
        let names: Vec<String> = available.iter().map(|m| m.name.clone()).collect();
        let resolved_name = Self::resolve_installed_model(selection, &names)?;
        available.iter().find(|m| m.name == resolved_name)
    }

    fn format_timeout_error(&self, timeout_secs: u64) -> String {
        format!(
            "Tempo limite de {} segundo(s) esgotado ao aguardar resposta do Ollama em '{}'.\n\
             Causa provável: o modelo pode estar sendo carregado na memória (RAM/VRAM) pela primeira vez ou o hardware está sobrecarregado.\n\
             Como resolver: aguarde alguns segundos e tente novamente, ou aumente 'request_timeout_secs' em 'config.toml' (ou via SERVERMIND_TIMEOUT_SECS).",
            timeout_secs, self.base_url
        )
    }

    fn format_connection_error(&self, err: &reqwest::Error) -> String {
        if err.is_timeout() {
            self.format_timeout_error(self.timeout_secs)
        } else if err.is_redirect() {
            format!(
                "Redirecionamento HTTP bloqueado por segurança ao acessar '{}'.\n\
                 Como resolver: verifique se 'ollama_url' aponta diretamente para o serviço local do Ollama.",
                self.base_url
            )
        } else {
            format!(
                "Não foi possível conectar ao serviço local do Ollama em '{}'.\n\
                 Detalhe técnico: {}\n\
                 Como resolver:\n\
                 1. Verifique se o Ollama está instalado (https://ollama.com).\n\
                 2. Inicie o serviço local em outro terminal executando: ollama serve\n\
                 3. Confirme se o endereço/porta em 'config.toml' ou SERVERMIND_OLLAMA_URL está correto.",
                self.base_url,
                Self::sanitize_diagnostic(&err.to_string())
            )
        }
    }

    fn sanitize_diagnostic(raw: &str) -> String {
        let single_line: String = raw
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        let collapsed = single_line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.chars().count() <= MAX_DIAGNOSTIC_CHARS {
            collapsed
        } else {
            let truncated: String = collapsed.chars().take(MAX_DIAGNOSTIC_CHARS).collect();
            format!("{}...", truncated)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ollama_client_new_validates_and_normalizes_url() {
        let client = OllamaClient::new("http://127.0.0.1:11434/".to_string(), 60)
            .expect("deve criar cliente com URL local válida");
        assert_eq!(client.base_url, "http://127.0.0.1:11434");
        assert_eq!(client.timeout_secs, 60);

        let client_v6 = OllamaClient::new("http://[::1]:11434".to_string(), 30)
            .expect("deve aceitar IPv6 loopback");
        assert_eq!(client_v6.base_url, "http://[::1]:11434");

        let client_localhost = OllamaClient::new("http://localhost:11434/".to_string(), 30)
            .expect("deve aceitar localhost com resolução de loopback");
        assert_eq!(client_localhost.base_url, "http://localhost:11434");
    }

    #[test]
    fn test_ollama_client_new_rejects_invalid_urls_and_zero_timeout() {
        assert!(OllamaClient::new("http://127.0.0.1:11434".to_string(), 0).is_err());
        assert!(OllamaClient::new("http://0.0.0.0:11434".to_string(), 30).is_err());
        assert!(OllamaClient::new("http://127.0.0.1@evil.com:11434".to_string(), 30).is_err());
        assert!(OllamaClient::new("https://api.openai.com/v1".to_string(), 30).is_err());
        assert!(OllamaClient::new("http://192.168.1.20:11434".to_string(), 30).is_err());
    }

    #[test]
    fn test_sanitize_diagnostic_collapses_control_chars_and_truncates() {
        let raw = format!("Erro\ncom\tquebra   de linha e {}", "x".repeat(250));
        let clean = OllamaClient::sanitize_diagnostic(&raw);
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\t'));
        assert!(clean.ends_with("..."));
        assert!(clean.chars().count() <= MAX_DIAGNOSTIC_CHARS + 3);
    }

    #[test]
    fn test_tags_response_deserializes_minimal_and_enriched_metadata() {
        let minimal_json = r#"{"models":[{"name":"llama3.2:latest"}]}"#;
        let minimal: TagsResponse =
            serde_json::from_str(minimal_json).expect("deve aceitar JSON mínimo de /api/tags");
        let list = minimal.models.expect("deve conter lista de modelos");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "llama3.2:latest");
        assert!(list[0].size.is_none());
        assert!(list[0].digest.is_none());
        assert!(list[0].details.is_none());

        let full_json = r#"{
            "models": [
                {
                    "name": "qwen2.5:7b",
                    "model": "qwen2.5:7b",
                    "modified_at": "2026-03-10T08:00:00Z",
                    "size": 4683087332,
                    "digest": "sha256:abcdef0123456789",
                    "details": {
                        "format": "gguf",
                        "family": "qwen2",
                        "parameter_size": "7.6B",
                        "quantization_level": "Q4_K_M"
                    }
                }
            ]
        }"#;
        let full: TagsResponse =
            serde_json::from_str(full_json).expect("deve aceitar JSON completo de /api/tags");
        let full_list = full.models.expect("deve conter lista de modelos");
        assert_eq!(full_list.len(), 1);
        let item = &full_list[0];
        assert_eq!(item.name, "qwen2.5:7b");
        assert_eq!(item.size, Some(4683087332));
        assert_eq!(item.digest.as_deref(), Some("sha256:abcdef0123456789"));
        let det = item.details.as_ref().expect("deve conter details");
        assert_eq!(det.family.as_deref(), Some("qwen2"));
        assert_eq!(det.parameter_size.as_deref(), Some("7.6B"));
        assert_eq!(det.quantization_level.as_deref(), Some("Q4_K_M"));

        let resolved = OllamaClient::resolve_installed_model_detail("qwen2.5", &full_list)
            .expect("deve resolver por prefixo");
        assert_eq!(resolved.name, "qwen2.5:7b");
    }

    #[test]
    fn test_ollama_send_chat_with_tools_handles_null_tool_calls_and_string_arguments() {
        use std::io::{Read, Write};
        use std::net::{Shutdown, TcpListener};

        let spawn_once = |body: String| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let url = format!("http://127.0.0.1:{}", addr.port());
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                while header_end.is_none() {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    header_end = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
                }
                if let Some(end) = header_end {
                    let headers = String::from_utf8_lossy(&buf[..end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while buf.len() < end + content_len {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                let _ = stream.shutdown(Shutdown::Write);
            });
            (url, handle)
        };

        let msgs = vec![Message::new(crate::chat::models::Role::User, "Teste")];

        // Caso 1: `tool_calls: null`
        let null_tools = serde_json::json!({
            "model": "qwen2.5:3b",
            "message": {
                "content": "Tudo certo no servidor.",
                "tool_calls": null
            },
            "done": true
        })
        .to_string();
        let (url_1, h1) = spawn_once(null_tools);
        let client_1 = OllamaClient::new(url_1, 10).unwrap();
        let out_1 = client_1
            .send_chat_with_tools("qwen2.5:3b", &msgs, &[], None)
            .expect("Ollama deve aceitar 'tool_calls': null");
        h1.join().unwrap();
        assert_eq!(
            out_1,
            BackendResponse::Text("Tudo certo no servidor.".to_string())
        );

        // Caso 2: `content: null` e `arguments` como string vazia / string JSON / "null" / omitido / objeto / malformado
        let tool_calls = serde_json::json!({
            "model": "qwen2.5:3b",
            "message": {
                "content": null,
                "tool_calls": [
                    { "function": { "name": "free", "arguments": "" } },
                    { "function": { "name": "df", "arguments": "{\"path\":\"/var\"}" } },
                    { "function": { "name": "uptime", "arguments": null } },
                    { "function": { "name": "df", "arguments": "{quebrado" } },
                    { "function": { "name": "free", "arguments": "null" } },
                    { "function": { "name": "uptime" } },
                    { "function": { "name": "df", "arguments": { "path": "/home" } } }
                ]
            },
            "done": true
        })
        .to_string();
        let (url_2, h2) = spawn_once(tool_calls);
        let client_2 = OllamaClient::new(url_2, 10).unwrap();
        let out_2 = client_2
            .send_chat_with_tools("qwen2.5:3b", &msgs, &[], None)
            .expect("Ollama deve aceitar content null e arguments string/null/objeto");
        h2.join().unwrap();
        match out_2 {
            BackendResponse::ToolCalls {
                assistant_text,
                calls,
            } => {
                assert!(assistant_text.is_none());
                assert_eq!(calls.len(), 7);
                assert_eq!(calls[0].arguments, serde_json::json!({}));
                assert_eq!(calls[1].arguments, serde_json::json!({ "path": "/var" }));
                assert_eq!(calls[2].arguments, serde_json::json!({}));
                assert_eq!(
                    calls[3].arguments,
                    serde_json::json!({ "raw": "{quebrado" })
                );
                assert_eq!(calls[4].arguments, serde_json::json!({}));
                assert_eq!(calls[5].arguments, serde_json::json!({}));
                assert_eq!(calls[6].arguments, serde_json::json!({ "path": "/home" }));
            }
            other => panic!("esperava BackendResponse::ToolCalls, obtido {:?}", other),
        }
    }

    #[test]
    fn test_ollama_send_chat_streaming_respects_timeout_override() {
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };
        use std::time::Instant;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://127.0.0.1:{}", addr.port());
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = Arc::clone(&done);
        let handle = std::thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
            // Mantém a conexão aberta sem responder até o cliente atingir o timeout curto.
            while !done_clone.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(20));
            }
        });

        let client = OllamaClient::new(url, 60).unwrap();
        let msgs = vec![Message::new(crate::chat::models::Role::User, "Teste")];
        let start = Instant::now();
        let err = client
            .send_chat_streaming(
                "qwen2.5:3b",
                &msgs,
                Some(Duration::from_millis(200)),
                |_| {},
            )
            .expect_err("streaming deve respeitar timeout_override curto em vez de 60s");
        let elapsed = start.elapsed();
        done.store(true, Ordering::SeqCst);
        let _ = handle.join();

        assert!(
            elapsed < Duration::from_secs(5),
            "timeout_override não foi aplicado ao streaming (levou {:?})",
            elapsed
        );
        assert!(
            err.to_lowercase().contains("tempo limite") || err.to_lowercase().contains("timeout"),
            "erro deveria reportar timeout; recebido: {}",
            err
        );
    }

    #[test]
    fn test_h7_ollama_wire_strips_sqlite_fields_and_sets_num_ctx() {
        use crate::chat::models::Role;
        use std::io::{Read, Write};
        use std::net::{Shutdown, TcpListener};

        let spawn_capture = |resp_body: String| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let url = format!("http://127.0.0.1:{}", addr.port());
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                while header_end.is_none() {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    header_end = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
                }
                if let Some(end) = header_end {
                    let headers = String::from_utf8_lossy(&buf[..end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while buf.len() < end + content_len {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                }
                let raw_req = String::from_utf8_lossy(&buf).into_owned();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                let _ = stream.shutdown(Shutdown::Write);
                raw_req
            });
            (url, handle)
        };

        let parse_req_json = |raw_req: &str| -> serde_json::Value {
            let body = raw_req
                .split_once("\r\n\r\n")
                .map(|(_, b)| b)
                .unwrap_or(raw_req);
            serde_json::from_str(body).expect("payload HTTP deve ser JSON válido")
        };

        let loaded_msg = Message {
            id: Some(99),
            conversation_id: Some(7),
            role: Role::User,
            content: "Verifique o disco.".to_string(),
            created_at: Some("2026-12-04 07:00:00".to_string()),
        };
        let tool = ToolSpec {
            name: "df".to_string(),
            description: "Mostra uso de disco".to_string(),
            input_schema: serde_json::json!({ "type": "object" }),
        };
        let ok_body = serde_json::json!({
            "model": "qwen2.5:3b",
            "message": { "content": "ok" },
            "done": true
        })
        .to_string();

        // 1. Com ferramentas (modo agente): sem metadados SQLite e num_ctx = 8192
        let (url_1, h1) = spawn_capture(ok_body.clone());
        let client_1 = OllamaClient::new(url_1, 10).unwrap();
        let _ = client_1
            .send_chat_with_tools(
                "qwen2.5:3b",
                std::slice::from_ref(&loaded_msg),
                std::slice::from_ref(&tool),
                None,
            )
            .expect("chamada com tools deve suceder");
        let req_1 = parse_req_json(&h1.join().unwrap());
        let m0 = req_1["messages"][0].as_object().unwrap();
        assert_eq!(
            m0.len(),
            2,
            "wire message deve conter apenas role e content: {:?}",
            m0
        );
        assert!(m0.get("id").is_none());
        assert!(m0.get("conversation_id").is_none());
        assert!(m0.get("created_at").is_none());
        assert_eq!(req_1["options"]["num_ctx"], DEFAULT_OLLAMA_AGENT_NUM_CTX);

        // 2. Chat comum em streaming (sem tools): num_ctx = 4096 e sem metadados SQLite
        let (url_2, h2) = spawn_capture(format!("{}\n", ok_body));
        let client_2 = OllamaClient::new(url_2, 10).unwrap();
        let _ = client_2
            .send_chat_streaming(
                "qwen2.5:3b",
                std::slice::from_ref(&loaded_msg),
                None,
                |_| {},
            )
            .expect("streaming deve suceder");
        let req_2 = parse_req_json(&h2.join().unwrap());
        let m0_stream = req_2["messages"][0].as_object().unwrap();
        assert_eq!(m0_stream.len(), 2);
        assert_eq!(req_2["options"]["num_ctx"], DEFAULT_OLLAMA_CHAT_NUM_CTX);

        // 3. Consolidação do agente (streaming com `tools: &[]`, mas com `<tool_output>` no histórico):
        //    mantém num_ctx = 8192 para evitar truncamento e reload de KV-cache.
        let consolidation_msgs = vec![
            loaded_msg.clone(),
            Message::new(
                Role::User,
                "<tool_output untrusted=\"true\" tool=\"df\" command=\"df -hT\" status=\"exit_code=0\">\n/dev/sda1 20%\n</tool_output>",
            ),
        ];
        let (url_3, h3) = spawn_capture(format!("{}\n", ok_body));
        let client_3 = OllamaClient::new(url_3, 10).unwrap();
        let _ = client_3
            .send_chat_streaming("qwen2.5:3b", &consolidation_msgs, None, |_| {})
            .expect("consolidação em streaming deve suceder");
        let req_3 = parse_req_json(&h3.join().unwrap());
        assert_eq!(req_3["options"]["num_ctx"], DEFAULT_OLLAMA_AGENT_NUM_CTX);

        // 4. Testes puros de `resolve_num_ctx_from_var` (sem mutar env global e sem corrida entre threads)
        assert_eq!(
            OllamaClient::resolve_num_ctx_from_var(
                Err(std::env::VarError::NotPresent),
                false,
                false
            )
            .unwrap()
            .map(|o| o.num_ctx),
            None
        );
        assert_eq!(
            OllamaClient::resolve_num_ctx_from_var(Ok("   ".to_string()), true, false)
                .unwrap()
                .map(|o| o.num_ctx),
            Some(DEFAULT_OLLAMA_CHAT_NUM_CTX)
        );
        assert_eq!(
            OllamaClient::resolve_num_ctx_from_var(
                Err(std::env::VarError::NotPresent),
                false,
                true
            )
            .unwrap()
            .map(|o| o.num_ctx),
            Some(DEFAULT_OLLAMA_AGENT_NUM_CTX)
        );
        for valid in ["1024", "16384", "65536"] {
            let expected: usize = valid.parse().unwrap();
            assert_eq!(
                OllamaClient::resolve_num_ctx_from_var(Ok(valid.to_string()), false, false)
                    .unwrap()
                    .map(|o| o.num_ctx),
                Some(expected)
            );
        }
        for bad in ["512", "100000", "abc", "-4096", "+4096"] {
            let err = OllamaClient::resolve_num_ctx_from_var(Ok(bad.to_string()), false, true)
                .expect_err("SERVERMIND_OLLAMA_NUM_CTX inválido deve falhar");
            assert!(
                err.contains(ENV_OLLAMA_NUM_CTX),
                "erro para {:?} deveria citar {}: {}",
                bad,
                ENV_OLLAMA_NUM_CTX,
                err
            );
        }
    }
}
