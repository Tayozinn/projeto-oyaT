use crate::agent::audit::AuditLogger;
use crate::agent::loop_runner::{run_readonly_agent_turn, AgentLoopLimits};
use crate::agent::runner::{CommandRunner, RealCommandRunner};
use crate::agent::tools::ReadonlyToolRegistry;
use crate::chat::backend::{
    ActiveBackend, BackendRequest, ClaudeBackend, ModelBackend, NeuralBackend, OllamaBackend,
    OpenAiCompatBackend, OpenAiProviderPreset, RemoteLimits,
};
use crate::chat::config::{AppConfig, SystemPromptMode, DEFAULT_CUSTOM_INSTRUCTIONS};
use crate::chat::models::{Conversation, MemoryEntry, Message, OllamaHealth, Role};
use crate::chat::ollama::OllamaClient;
use crate::chat::storage::Storage;
use std::sync::Arc;

pub const SETTING_ACTIVE_MODEL: &str = "active_model";
pub const SETTING_CUSTOM_INSTRUCTIONS: &str = "custom_instructions";

/// Núcleo conversacional do SERVERMIND AI (Fase 3 — `ModelBackend` trocável).
/// Desacoplado da interface de terminal e responsável por coordenar backend ativo,
/// histórico de conversas, instruções personalizadas com travas de segurança e memórias explícitas.
pub struct AgentSession {
    config: AppConfig,
    storage: Storage,
    ollama: OllamaClient,
    backend: ActiveBackend,
    remote_model_override: Option<String>,
    agent_mode_enabled: bool,
    tool_registry: ReadonlyToolRegistry,
    command_runner: Arc<dyn CommandRunner>,
    audit_logger: AuditLogger,
    current_conversation: Conversation,
    context_messages: Vec<Message>,
}

impl AgentSession {
    pub fn new(
        mut config: AppConfig,
        storage: Storage,
        ollama: OllamaClient,
    ) -> Result<Self, String> {
        // Restaura o modelo persistido localmente (a menos que SERVERMIND_MODEL tenha sido forçado no ambiente)
        if !config.model_from_env {
            if let Some(saved_model) = storage.get_setting(SETTING_ACTIVE_MODEL)? {
                let trimmed = saved_model.trim();
                if !trimmed.is_empty() {
                    config.model = trimmed.to_string();
                }
            }
        }

        // Restaura instruções personalizadas persistidas no SQLite, propagando erros reais do banco
        if let Some(saved_instructions) = storage.get_setting(SETTING_CUSTOM_INSTRUCTIONS)? {
            config.custom_instructions =
                AppConfig::validate_custom_instructions(&saved_instructions).map_err(|_| {
                    "As instruções personalizadas salvas no banco SQLite são inválidas (vazias ou acima do limite permitido).\n\
                     Causa: o valor armazenado em 'app_settings' não atende às regras atuais de validação.\n\
                     Próxima ação: corrija ou remova a chave 'custom_instructions' em 'app_settings' no banco SQLite, ou defina outro banco via SERVERMIND_DB_PATH."
                        .to_string()
                })?;
        }

        let memories = storage.list_memories()?;
        let system_prompt = config.effective_system_prompt(&memories);

        let current_conversation = storage.create_conversation("Nova conversa", &config.model)?;

        let system_msg = Message::new(Role::System, system_prompt);
        let default_backend = ActiveBackend::Ollama(OllamaBackend::new(ollama.clone()));
        let audit_logger = AuditLogger::from_config_dir(&config.config_dir());

        Ok(Self {
            config,
            storage,
            ollama,
            backend: default_backend,
            remote_model_override: None,
            agent_mode_enabled: false,
            tool_registry: ReadonlyToolRegistry::new(),
            command_runner: Arc::new(RealCommandRunner),
            audit_logger,
            current_conversation,
            context_messages: vec![system_msg],
        })
    }

    pub fn is_agent_mode_enabled(&self) -> bool {
        self.agent_mode_enabled
    }

    pub fn prompt_mode(&self) -> SystemPromptMode {
        if self.agent_mode_enabled {
            SystemPromptMode::ReadonlyAgent
        } else {
            SystemPromptMode::Advisory
        }
    }

    pub fn set_agent_mode(&mut self, enabled: bool) {
        self.agent_mode_enabled = enabled;
        // Atualização imediata best-effort; `send_user_message_inner` sempre revalida com `?`
        // via `refresh_system_message_in_context()` antes de enviar qualquer mensagem ao backend.
        if let Ok(prompt) = self.build_effective_system_prompt() {
            self.replace_system_message_in_context(prompt);
        }
    }

    pub fn tool_registry(&self) -> &ReadonlyToolRegistry {
        &self.tool_registry
    }

    pub fn audit_logger(&self) -> &AuditLogger {
        &self.audit_logger
    }

    #[cfg(test)]
    pub fn set_command_runner(&mut self, runner: Arc<dyn CommandRunner>) {
        self.command_runner = runner;
    }

    pub fn active_backend(&self) -> &ActiveBackend {
        &self.backend
    }

    pub fn active_model_label(&self) -> String {
        let base = match &self.backend {
            ActiveBackend::Ollama(_) => self.config.model.clone(),
            ActiveBackend::Neural(nb) => nb.model_label(),
            ActiveBackend::Claude(cb) => format!(
                "claude:{} [REMOTO]",
                self.remote_model_override
                    .as_deref()
                    .unwrap_or_else(|| cb.default_model())
            ),
            ActiveBackend::OpenAiCompat(ob) => format!(
                "{}:{} [REMOTO]",
                ob.preset().backend_id(),
                self.remote_model_override
                    .as_deref()
                    .unwrap_or_else(|| ob.default_model())
            ),
        };
        if self.agent_mode_enabled {
            format!("{} | AGENTE:RO", base)
        } else {
            base
        }
    }

    pub fn use_ollama_backend(&mut self) {
        self.remote_model_override = None;
        self.backend = ActiveBackend::Ollama(OllamaBackend::new(self.ollama.clone()));
    }

    pub fn use_neural_backend(
        &mut self,
        checkpoint_dir: &std::path::Path,
    ) -> Result<(usize, f32), String> {
        let nb = NeuralBackend::load_from_dir(checkpoint_dir)?;
        let info = (nb.engine.step, nb.engine.best_val_loss);
        self.remote_model_override = None;
        self.backend = ActiveBackend::Neural(Box::new(nb));
        Ok(info)
    }

    pub fn use_claude_backend(
        &mut self,
        model_override: Option<&str>,
    ) -> Result<(String, String, RemoteLimits), String> {
        let limits = RemoteLimits::from_env_with_timeout(self.config.request_timeout_secs)?;
        let cb = ClaudeBackend::from_env(model_override, limits)?;
        let model_name = cb.default_model().to_string();
        let endpoint = cb.endpoint_url().to_string();
        self.remote_model_override = Some(model_name.clone());
        self.backend = ActiveBackend::Claude(cb);
        Ok((endpoint, model_name, limits))
    }

    pub fn use_openai_compat_backend(
        &mut self,
        preset: OpenAiProviderPreset,
        model_override: Option<&str>,
    ) -> Result<(String, String, RemoteLimits), String> {
        let limits = RemoteLimits::from_env_with_timeout(self.config.request_timeout_secs)?;
        let ob = OpenAiCompatBackend::from_env(preset, model_override, limits)?;
        let model_name = ob.default_model().to_string();
        let endpoint = ob.endpoint_url().to_string();
        self.remote_model_override = Some(model_name.clone());
        self.backend = ActiveBackend::OpenAiCompat(ob);
        Ok((endpoint, model_name, limits))
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn current_conversation(&self) -> &Conversation {
        &self.current_conversation
    }

    /// Verifica a saúde do Ollama local e a disponibilidade do modelo ativo.
    pub fn check_health(&self) -> OllamaHealth {
        self.ollama.check_health(&self.config.model)
    }

    /// Consulta o Ollama local e retorna a lista de modelos instalados.
    pub fn list_installed_models(&self) -> Result<Vec<String>, String> {
        self.ollama.list_installed_models()
    }

    /// Seleciona um modelo instalado no Ollama local (por nome ou índice `1..=N`),
    /// valida sua existência sem baixar modelos automaticamente e persiste a escolha localmente.
    pub fn select_installed_model(&mut self, selection: &str) -> Result<String, String> {
        let trimmed = selection.trim();
        if trimmed.is_empty() {
            return Err(
                "Informe o nome ou o número do modelo instalado que deseja selecionar.".to_string(),
            );
        }

        let installed = self.ollama.list_installed_models()?;
        if installed.is_empty() {
            return Err(format!(
                "Nenhum modelo está instalado no Ollama local ({}).\n\
                 O SERVERMIND AI não baixa modelos automaticamente.\n\
                 Como resolver:\n\
                 1. Em outro terminal, instale um modelo manualmente: ollama pull llama3.2\n\
                 2. Em seguida, execute `:models` novamente para selecioná-lo.",
                self.config.ollama_url
            ));
        }

        let resolved = OllamaClient::resolve_installed_model(trimmed, &installed).ok_or_else(|| {
            let numbered: Vec<String> = installed
                .iter()
                .enumerate()
                .map(|(i, m)| format!("  [{}] {}", i + 1, m))
                .collect();
            format!(
                "O modelo '{}' não está instalado no Ollama local.\n\
                 O SERVERMIND AI não realiza download automático de modelos.\n\
                 Modelos instalados disponíveis para seleção imediata:\n{}\n\
                 Use `:model <número ou nome>` para escolher um deles, ou execute `ollama pull {}` manualmente no terminal.",
                trimmed,
                numbered.join("\n"),
                trimmed
            )
        })?;

        let mut updated_cfg = self.config.clone();
        updated_cfg.model = resolved.clone();

        // Persiste no SQLite e no arquivo config.toml antes de mutar o estado em memória
        self.storage.set_setting(SETTING_ACTIVE_MODEL, &resolved)?;
        if let Err(err) = self
            .storage
            .update_conversation_model(self.current_conversation.id, &resolved)
        {
            let _ = self
                .storage
                .set_setting(SETTING_ACTIVE_MODEL, &self.config.model);
            return Err(err);
        }
        if let Err(err) = updated_cfg.save_to_file() {
            let _ = self
                .storage
                .set_setting(SETTING_ACTIVE_MODEL, &self.config.model);
            let _ = self.storage.update_conversation_model(
                self.current_conversation.id,
                &self.current_conversation.model,
            );
            return Err(err);
        }

        self.config.model = resolved.clone();
        self.current_conversation.model = resolved.clone();

        Ok(resolved)
    }

    /// Inicia uma nova conversa separada no SQLite, preservando integralmente todas as conversas anteriores.
    pub fn start_new_conversation(&mut self) -> Result<&Conversation, String> {
        let system_prompt = self.build_effective_system_prompt()?;
        let conv = self
            .storage
            .create_conversation("Nova conversa", &self.config.model)?;
        self.current_conversation = conv;
        self.context_messages = vec![Message::new(Role::System, system_prompt)];
        Ok(&self.current_conversation)
    }

    /// Carrega e reabre uma conversa existente do SQLite pelo ID, restaurando todo o seu contexto
    /// sem apagar nem sobrescrever outras conversas.
    pub fn load_conversation(&mut self, conversation_id: i64) -> Result<usize, String> {
        let conv = self
            .storage
            .get_conversation(conversation_id)?
            .ok_or_else(|| {
                format!(
                    "Conversa #{} não encontrada no banco SQLite. Use `:history` para ver os IDs disponíveis.",
                    conversation_id
                )
            })?;

        let saved_messages = self.storage.get_messages(conversation_id)?;
        let system_prompt = self.build_effective_system_prompt()?;
        let mut context = vec![Message::new(Role::System, system_prompt)];
        let count = saved_messages.len();
        context.extend(saved_messages);

        self.current_conversation = conv;
        self.context_messages = context;
        Ok(count)
    }

    /// Lista as conversas salvas no banco local sem modificá-las.
    pub fn list_conversations(&self, limit: usize) -> Result<Vec<Conversation>, String> {
        self.storage.list_conversations(limit)
    }

    /// Retorna as mensagens da conversa atual (excluindo o prompt de sistema interno).
    pub fn visible_messages(&self) -> Vec<&Message> {
        self.context_messages
            .iter()
            .filter(|m| m.role != Role::System)
            .collect()
    }

    /// Retorna as instruções personalizadas atualmente ativas.
    pub fn custom_instructions(&self) -> &str {
        &self.config.custom_instructions
    }

    /// Indica se as instruções atuais são exatamente as instruções padrão.
    pub fn is_default_instructions(&self) -> bool {
        self.config.custom_instructions.trim() == DEFAULT_CUSTOM_INSTRUCTIONS.trim()
    }

    /// Valida, aplica e persiste localmente novas instruções para o assistente,
    /// preservando sempre as diretrizes imutáveis de segurança.
    pub fn set_custom_instructions(&mut self, raw_input: &str) -> Result<(), String> {
        let validated = AppConfig::validate_custom_instructions(raw_input)?;
        self.apply_custom_instructions(validated)
    }

    /// Restaura as instruções personalizadas para o valor padrão e persiste a alteração localmente.
    pub fn reset_custom_instructions(&mut self) -> Result<(), String> {
        self.apply_custom_instructions(DEFAULT_CUSTOM_INSTRUCTIONS.to_string())
    }

    fn apply_custom_instructions(&mut self, new_instructions: String) -> Result<(), String> {
        let mut updated_cfg = self.config.clone();
        updated_cfg.custom_instructions = new_instructions.clone();

        let memories = self.storage.list_memories()?;
        let new_prompt =
            updated_cfg.effective_system_prompt_for_mode(&memories, self.prompt_mode());

        self.storage
            .set_setting(SETTING_CUSTOM_INSTRUCTIONS, &new_instructions)?;
        if let Err(err) = updated_cfg.save_to_file() {
            let _ = self.storage.set_setting(
                SETTING_CUSTOM_INSTRUCTIONS,
                &self.config.custom_instructions,
            );
            return Err(err);
        }

        self.config.custom_instructions = new_instructions;
        self.replace_system_message_in_context(new_prompt);
        Ok(())
    }

    /// Salva uma memória explicitamente solicitada pelo administrador por comando dedicado.
    pub fn add_explicit_memory(&mut self, content: &str) -> Result<MemoryEntry, String> {
        let entry = self.storage.add_memory(content)?;
        self.refresh_system_message_in_context()?;
        Ok(entry)
    }

    /// Lista todas as memórias explícitas salvas no SQLite.
    pub fn list_memories(&self) -> Result<Vec<MemoryEntry>, String> {
        self.storage.list_memories()
    }

    /// Remove uma memória explícita pelo ID e atualiza o contexto de sistema.
    pub fn delete_memory(&mut self, memory_id: i64) -> Result<bool, String> {
        let removed = self.storage.delete_memory(memory_id)?;
        if removed {
            self.refresh_system_message_in_context()?;
        }
        Ok(removed)
    }

    /// Envia uma mensagem comum do administrador ao modelo ativo no Ollama, mantendo o contexto
    /// da conversa atual e salvando apenas as mensagens da conversa no SQLite (nunca salva memórias implicitamente).
    #[cfg(test)]
    pub fn send_user_message(&mut self, user_input: &str) -> Result<String, String> {
        self.send_user_message_inner(user_input, None)
    }

    /// Versão em streaming de [`Self::send_user_message`]: transmite cada fragmento recebido
    /// do Ollama via `on_chunk` e aplica os guardrails determinísticos antes de persistir.
    pub fn send_user_message_streaming<F>(
        &mut self,
        user_input: &str,
        mut on_chunk: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        self.send_user_message_inner(user_input, Some(&mut on_chunk))
    }

    fn send_user_message_inner(
        &mut self,
        user_input: &str,
        on_chunk: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String, String> {
        let trimmed = user_input.trim();
        if trimmed.is_empty() {
            return Err("A mensagem não pode estar vazia.".to_string());
        }

        let is_first_user_msg = !self.context_messages.iter().any(|m| m.role == Role::User);
        self.refresh_system_message_in_context()?;
        let is_default_title = self.current_conversation.title == "Nova conversa";
        let new_title = if is_first_user_msg && is_default_title {
            Some(Self::summarize_title(trimmed))
        } else {
            None
        };

        let user_msg = Message::new(Role::User, trimmed);
        const MAX_CONTEXT_HISTORY_MSGS: usize = 12;
        let mut request_messages = Vec::with_capacity(MAX_CONTEXT_HISTORY_MSGS + 3);
        if let Some(sys) = self
            .context_messages
            .first()
            .filter(|m| m.role == Role::System)
        {
            request_messages.push(sys.clone());
        }
        let non_system: Vec<&Message> = self
            .context_messages
            .iter()
            .filter(|m| m.role != Role::System)
            .collect();
        let skip = non_system.len().saturating_sub(MAX_CONTEXT_HISTORY_MSGS);
        for msg in non_system.into_iter().skip(skip) {
            request_messages.push(msg.clone());
        }
        let kb_hits = crate::chat::knowledge::retrieve_relevant_notes_from_dir(
            &self.config.config_dir(),
            trimmed,
            2,
        );
        if let Some(grounding) = crate::chat::knowledge::format_grounding_note(&kb_hits) {
            request_messages.push(Message::new(Role::System, grounding));
        }
        request_messages.push(user_msg.clone());

        let target_model = self
            .remote_model_override
            .as_deref()
            .unwrap_or(&self.config.model);
        let raw_reply = if self.agent_mode_enabled {
            let outcome = run_readonly_agent_turn(
                self.backend.as_model_backend(),
                target_model,
                &request_messages,
                trimmed,
                &self.tool_registry,
                self.command_runner.as_ref(),
                &self.audit_logger,
                AgentLoopLimits::default(),
                on_chunk,
            )?;
            outcome.final_reply
        } else {
            let backend_resp = self.backend.as_model_backend().generate(
                BackendRequest {
                    model: target_model,
                    messages: &request_messages,
                    tools: &[],
                    user_prompt: trimmed,
                    timeout_override: None,
                },
                on_chunk,
            )?;
            backend_resp.into_display_text()
        };
        let reply = crate::chat::guardrails::apply_advisory_guardrails(trimmed, &raw_reply);

        let _ = self.storage.save_conversation_turn(
            self.current_conversation.id,
            trimmed,
            &reply,
            new_title.as_deref(),
        )?;

        if let Some(title) = new_title {
            self.current_conversation.title = title;
        }
        self.current_conversation.message_count += 2;
        self.context_messages.push(user_msg);
        self.context_messages
            .push(Message::new(Role::Assistant, reply.clone()));

        Ok(reply)
    }

    fn build_effective_system_prompt(&self) -> Result<String, String> {
        let memories = self.storage.list_memories()?;
        Ok(self
            .config
            .effective_system_prompt_for_mode(&memories, self.prompt_mode()))
    }

    fn refresh_system_message_in_context(&mut self) -> Result<(), String> {
        let new_prompt = self.build_effective_system_prompt()?;
        self.replace_system_message_in_context(new_prompt);
        Ok(())
    }

    fn replace_system_message_in_context(&mut self, new_prompt: String) {
        if let Some(first) = self.context_messages.first_mut() {
            if first.role == Role::System {
                first.content = new_prompt;
                return;
            }
        }
        self.context_messages
            .insert(0, Message::new(Role::System, new_prompt));
    }

    fn summarize_title(first_message: &str) -> String {
        let single_line = first_message
            .lines()
            .next()
            .unwrap_or("Nova conversa")
            .trim();
        let max_chars = 50;
        let char_count = single_line.chars().count();
        if char_count <= max_chars {
            single_line.to_string()
        } else {
            let truncated: String = single_line.chars().take(max_chars).collect();
            format!("{}...", truncated)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{MockOllamaServer, TempDirGuard};

    fn make_session(base_url: &str, temp: &TempDirGuard) -> AgentSession {
        let cfg = AppConfig {
            config_file_path: temp.path.join("config.toml").to_string_lossy().to_string(),
            ollama_url: base_url.to_string(),
            model: "llama3.2".to_string(),
            database_path: temp
                .path
                .join("agent_prompt.db")
                .to_string_lossy()
                .to_string(),
            request_timeout_secs: 30,
            custom_instructions: DEFAULT_CUSTOM_INSTRUCTIONS.to_string(),
            config_source: "teste".to_string(),
            model_from_env: false,
        };
        let storage = Storage::new(&cfg.database_path).expect("deve abrir SQLite de teste");
        let ollama = OllamaClient::new(cfg.ollama_url.clone(), cfg.request_timeout_secs)
            .expect("deve criar OllamaClient local");
        AgentSession::new(cfg, storage, ollama).expect("deve iniciar AgentSession")
    }

    fn extract_system_contents(raw_http: &str) -> Vec<String> {
        let body = raw_http
            .split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .unwrap_or(raw_http);
        let json: serde_json::Value =
            serde_json::from_str(body).expect("corpo HTTP deve ser JSON válido");
        json["messages"]
            .as_array()
            .expect("messages deve ser array")
            .iter()
            .filter(|m| m["role"].as_str() == Some("system"))
            .filter_map(|m| m["content"].as_str().map(ToString::to_string))
            .collect()
    }

    #[test]
    fn test_agent_mode_system_prompt_has_no_advisory_contradiction() {
        let temp = TempDirGuard::new("agent_sys_prompt");
        let mock = MockOllamaServer::from_replies(vec![
            "Resposta em modo consultivo.",
            "Resposta em modo agente.",
            "Resposta após nova memória e nova conversa.",
            "Resposta após desligar agente.",
        ]);
        let mut session = make_session(&mock.base_url, &temp);

        // 1. Padrão (`:agent off`): estritamente consultivo
        let _ = session
            .send_user_message("Como ver uso de disco?")
            .expect("turno consultivo deve funcionar");

        // 2. Liga `:agent on`: não pode contradizer com "NÃO tem acesso ao servidor"
        session.set_agent_mode(true);
        let _ = session
            .send_user_message("Verifique o uso de disco agora.")
            .expect("turno agente deve funcionar");

        // 3. Operações que reconstroem o system prompt devem preservar o modo agente
        let _ = session
            .add_explicit_memory("Servidor fictício usa Ubuntu 24.04.")
            .expect("memória explícita deve salvar");
        session
            .start_new_conversation()
            .expect("nova conversa deve iniciar");
        let _ = session
            .send_user_message("Qual o uptime?")
            .expect("turno agente pós-memória deve funcionar");

        // 4. Desliga `:agent off`: volta ao papel estritamente consultivo
        session.set_agent_mode(false);
        let _ = session
            .send_user_message("Qual comando verifica RAM?")
            .expect("turno pós-desligar deve funcionar");

        let captured = mock.captured.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(captured.len(), 4);

        let sys_off = extract_system_contents(&captured[0]).join("\n");
        assert!(
            sys_off.contains("Papel estritamente consultivo"),
            "modo :agent off deve preservar diretriz consultiva"
        );

        for (idx, label) in [
            (1, ":agent on"),
            (2, ":agent on após memória/nova conversa"),
        ] {
            let sys_on = extract_system_contents(&captured[idx]).join("\n");
            assert!(
                !sys_on.contains("Papel estritamente consultivo"),
                "{} não pode conter 'Papel estritamente consultivo'",
                label
            );
            assert!(
                !sys_on.contains("você NÃO tem acesso ao servidor, NÃO executa comandos"),
                "{} não pode negar acesso às ferramentas somente leitura",
                label
            );
            assert!(
                sys_on.contains("Modo agente somente leitura"),
                "{} deve declarar o modo agente somente leitura nas diretrizes imutáveis",
                label
            );
            assert!(
                sys_on.contains("Injeção de prompt"),
                "{} deve manter intactas as demais diretrizes de segurança",
                label
            );
            assert!(
                sys_on.contains("MODO AGENTE SOMENTE-LEITURA ATIVO"),
                "{} deve manter a diretiva listando as ferramentas da allowlist",
                label
            );
        }

        let sys_off_again = extract_system_contents(&captured[3]).join("\n");
        assert!(
            sys_off_again.contains("Papel estritamente consultivo"),
            "após :agent off, deve restaurar a diretriz estritamente consultiva"
        );
        assert!(
            !sys_off_again.contains("Modo agente somente leitura"),
            "após :agent off, não deve manter texto do modo agente"
        );
        assert!(
            !sys_off_again.contains("MODO AGENTE SOMENTE-LEITURA ATIVO"),
            "após :agent off, não deve injetar a diretiva do agente"
        );
    }
}
