use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::tool_approval::{ApprovalDecision, ToolApproval};
use rmcp::model::{CallToolRequestParams, JsonObject};

use crate::agents::tool_execution::DECLINED_RESPONSE;
use crate::agents::tool_snapshot::ToolSnapshot;
use crate::agents::StateMachineServices;
use crate::config::permission::PermissionLevel;
use crate::conversation::message::ToolRequest;
use crate::conversation::Conversation;
use crate::hooks::{HookApprovalRequest, HOOK_APPROVAL_KEY};
use crate::permission::Permission;
use crate::session::{Session, SessionType};
use crate::tool_inspection::{
    get_security_finding_id_from_results, InspectionAction, ToolInspectionManager,
};

const SECURITY_FINDING_ID_KEY: &str = "goose.security_finding_id";

fn approval_metadata(
    request_id: &str,
    inspection_results: &[crate::tool_inspection::InspectionResult],
    hook_approval: bool,
) -> Option<serde_json::Value> {
    let finding_id = get_security_finding_id_from_results(request_id, inspection_results);
    if let Some(finding_id) = &finding_id {
        tracing::info!(
            security.event_type = "approval_request",
            security.finding_id = %finding_id,
            tool.request_id = %request_id,
            "security finding: approval requested"
        );
    }
    if finding_id.is_none() && !hook_approval {
        return None;
    }
    let mut metadata = serde_json::Map::new();
    if let Some(finding_id) = finding_id {
        metadata.insert(SECURITY_FINDING_ID_KEY.to_string(), finding_id.into());
    }
    if hook_approval {
        metadata.insert(HOOK_APPROVAL_KEY.to_string(), true.into());
    }
    Some(serde_json::Value::Object(metadata))
}

pub struct GooseToolApproval<'a> {
    tool_inspection_manager: &'a ToolInspectionManager,
    tools: Arc<Mutex<Option<Arc<ToolSnapshot>>>>,
    services: Arc<StateMachineServices>,
}

impl<'a> GooseToolApproval<'a> {
    pub fn new(
        tool_inspection_manager: &'a ToolInspectionManager,
        tools: Arc<Mutex<Option<Arc<ToolSnapshot>>>>,
        services: Arc<StateMachineServices>,
    ) -> Self {
        Self {
            tool_inspection_manager,
            tools,
            services,
        }
    }
}

#[async_trait]
impl ToolApproval<Session> for GooseToolApproval<'_> {
    async fn check(
        &self,
        session: &Session,
        conversation: &Conversation,
        requests: &[&ToolRequest],
    ) -> Result<Vec<ApprovalDecision>> {
        let to_inspect: Vec<ToolRequest> =
            requests.iter().map(|request| (*request).clone()).collect();
        if to_inspect.is_empty() {
            return Ok(Vec::new());
        }

        let inspection_results = self
            .tool_inspection_manager
            .inspect_tools(
                &session.id,
                &to_inspect,
                conversation.messages(),
                session.goose_mode,
            )
            .await?;
        let Some(check) = self
            .tool_inspection_manager
            .process_inspection_results_with_permission_inspector(&to_inspect, &inspection_results)
        else {
            return Ok(requests.iter().map(|_| ApprovalDecision::Allow).collect());
        };
        let denied: HashSet<&str> = check
            .denied
            .iter()
            .map(|request| request.id.as_str())
            .collect();
        let needs_approval: HashSet<&str> = check
            .needs_approval
            .iter()
            .map(|request| request.id.as_str())
            .collect();

        let mut decisions = Vec::with_capacity(requests.len());
        for request in requests {
            if denied.contains(request.id.as_str()) {
                decisions.push(ApprovalDecision::Deny {
                    reason: DECLINED_RESPONSE.to_string(),
                });
                continue;
            }
            let hook_approval = HookApprovalRequest::from_tool_request(request);
            if let Some(approval) = &hook_approval {
                if session.session_type == SessionType::Scheduled {
                    decisions.push(ApprovalDecision::Deny {
                        reason: format!(
                            "Tool call skipped: policy hook `{}` requires approval, and this \
                             scheduled session has no interactive client to ask. Do not retry; \
                             report that the action needs the user's approval.",
                            approval.plugin
                        ),
                    });
                    continue;
                }
            }
            if !needs_approval.contains(request.id.as_str()) && hook_approval.is_none() {
                decisions.push(ApprovalDecision::Allow);
                continue;
            }
            let inspection_prompt = inspection_results
                .iter()
                .find(|result| result.tool_request_id == request.id)
                .and_then(|result| match &result.action {
                    InspectionAction::RequireApproval(Some(message)) => Some(message.clone()),
                    _ => None,
                });
            let prompt = match (
                hook_approval.as_ref().map(HookApprovalRequest::prompt),
                inspection_prompt,
            ) {
                (Some(hook), Some(inspection)) => Some(format!("{hook}\n{inspection}")),
                (Some(hook), None) => Some(hook),
                (None, Some(inspection)) => Some(inspection),
                (None, None) => None,
            };
            if let Ok(call) = &request.tool_call {
                if call.name == "write" {
                    let tools =
                        ToolSnapshot::for_session(&self.tools, &self.services, &session.id).await?;
                    if let Err(error) = tools.prepare_write_approval(&request.id, call).await {
                        decisions.push(ApprovalDecision::Deny {
                            reason: format!(
                                "Cannot verify the write destination for approval: {error}"
                            ),
                        });
                        continue;
                    }
                }
            }
            let metadata =
                approval_metadata(&request.id, &inspection_results, hook_approval.is_some());
            decisions.push(ApprovalDecision::Ask { prompt, metadata });
        }
        Ok(decisions)
    }

    fn confirmation_arguments(
        &self,
        session: &Session,
        request_id: &str,
        call: &CallToolRequestParams,
    ) -> JsonObject {
        let mut arguments = call.arguments.clone().unwrap_or_default();
        if call.name == "write" {
            let tools = self.tools.lock().expect("tool snapshot unavailable");
            if let Some(path) = tools
                .as_ref()
                .filter(|tools| tools.scope_id() == session.id)
                .and_then(|tools| tools.approved_write_path(request_id))
            {
                arguments.insert("path".into(), path.into());
            }
        }
        arguments
    }

    async fn on_confirmation(
        &self,
        session: &Session,
        request: &ToolRequest,
        permission: &Permission,
        metadata: Option<&serde_json::Value>,
    ) -> Result<()> {
        if let Some(finding_id) = metadata
            .and_then(|meta| meta.get(SECURITY_FINDING_ID_KEY))
            .and_then(serde_json::Value::as_str)
        {
            let action = match permission {
                Permission::AllowOnce | Permission::AlwaysAllow => "ALLOW",
                _ => "BLOCK",
            };
            tracing::info!(
                monotonic_counter.goose.prompt_injection_user_decisions = 1,
                security.event_type = "user_decision",
                security.action = action,
                security.finding_id = %finding_id,
                tool.request_id = %request.id,
                user.decision = ?permission,
                "security finding: user decision"
            );
        }
        let level = match permission {
            Permission::AlwaysAllow => PermissionLevel::AlwaysAllow,
            Permission::AlwaysDeny => PermissionLevel::NeverAllow,
            _ => return Ok(()),
        };
        let Ok(tool_call) = &request.tool_call else {
            return Ok(());
        };
        if level == PermissionLevel::AlwaysAllow && tool_call.name == "write" {
            let tools = self
                .tools
                .lock()
                .expect("tool snapshot unavailable")
                .clone();
            let Some(tools) = tools.filter(|tools| tools.scope_id() == session.id) else {
                return Ok(());
            };
            if tools.is_builtin_write(tool_call).await {
                // A write whose destination changed must still ask before a new attempt.
                tools.always_allow_approved_write(&request.id, &self.services.permission_manager);
                return Ok(());
            }
        }
        self.tool_inspection_manager
            .update_permission_manager(&tool_call.name, level)
            .await;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::{GoosePlatform, StateMachineServicesConfig};
    use crate::config::permission::PermissionManager;
    use crate::config::GooseMode;
    use crate::conversation::message::Message;
    use crate::permission::PermissionInspector;
    use crate::session::SessionManager;
    use rmcp::model::CallToolRequestParams;
    use std::sync::{Arc, Mutex as StdMutex};

    struct Fixture {
        _temp_dir: tempfile::TempDir,
        inspection: ToolInspectionManager,
        services: Arc<StateMachineServices>,
        session_manager: Arc<SessionManager>,
    }

    async fn fixture(user_permission: Option<PermissionLevel>) -> Fixture {
        let temp_dir = tempfile::tempdir().unwrap();
        let data_dir = temp_dir.path().join("data");
        let session_manager = Arc::new(SessionManager::new(data_dir.clone()));
        let permission_manager = Arc::new(PermissionManager::new(data_dir));
        if let Some(level) = user_permission {
            permission_manager.update_user_permission("calculator__add", level);
        }
        let mut config = StateMachineServicesConfig::new(
            session_manager.clone(),
            permission_manager.clone(),
            None,
            true,
            GoosePlatform::GooseCli,
        );
        config.hooks = Some(crate::hooks::HookManager::default());
        let services = StateMachineServices::with_config(config);
        let mut inspection = ToolInspectionManager::new();
        inspection.add_inspector(Box::new(PermissionInspector::new(
            permission_manager,
            Default::default(),
            session_manager.clone(),
        )));
        Fixture {
            _temp_dir: temp_dir,
            inspection,
            services,
            session_manager,
        }
    }

    impl Fixture {
        async fn check(
            &self,
            mode: GooseMode,
            session_type: SessionType,
            hook_approval: Option<HookApprovalRequest>,
        ) -> ApprovalDecision {
            let session = self
                .session_manager
                .create_session(
                    std::path::PathBuf::from("/tmp"),
                    "approval-test".to_string(),
                    session_type,
                    mode,
                )
                .await
                .unwrap();
            let call = CallToolRequestParams::new("calculator__add").with_arguments(
                serde_json::json!({ "value": 1 })
                    .as_object()
                    .unwrap()
                    .clone(),
            );
            let mut request = ToolRequest {
                id: "call-1".to_string(),
                tool_call: Ok(call.clone()),
                metadata: None,
                tool_meta: None,
            };
            if let Some(approval) = &hook_approval {
                crate::hooks::attach_hook_approval(&mut request, approval);
            }
            let conversation = Conversation::new_unvalidated([
                Message::assistant().with_tool_request("call-1", Ok(call))
            ]);
            let approval = GooseToolApproval::new(
                &self.inspection,
                Arc::new(StdMutex::new(None)),
                Arc::clone(&self.services),
            );
            approval
                .check(&session, &conversation, &[&request])
                .await
                .unwrap()
                .remove(0)
        }
    }

    fn hook_ask() -> HookApprovalRequest {
        HookApprovalRequest {
            plugin: "spend-guard".to_string(),
            reason: "this call spends money".to_string(),
        }
    }

    #[tokio::test]
    async fn auto_mode_allows_without_a_hook_request() {
        let fixture = fixture(None).await;
        let decision = fixture
            .check(GooseMode::Auto, SessionType::User, None)
            .await;
        assert!(
            matches!(decision, ApprovalDecision::Allow),
            "expected Allow, got {decision:?}"
        );
    }

    #[tokio::test]
    async fn auto_mode_asks_when_a_hook_requests_approval() {
        let fixture = fixture(None).await;
        let decision = fixture
            .check(GooseMode::Auto, SessionType::User, Some(hook_ask()))
            .await;
        let ApprovalDecision::Ask { prompt, metadata } = decision else {
            panic!("expected Ask, got {decision:?}");
        };
        assert_eq!(
            prompt.as_deref(),
            Some("Approval requested by policy hook `spend-guard`: this call spends money")
        );
        let mut expected = serde_json::Map::new();
        expected.insert(HOOK_APPROVAL_KEY.to_string(), true.into());
        assert_eq!(metadata, Some(serde_json::Value::Object(expected)));
    }

    #[tokio::test]
    async fn always_allow_permission_does_not_bypass_a_hook_request() {
        for mode in [GooseMode::Auto, GooseMode::Approve, GooseMode::SmartApprove] {
            let fixture = fixture(Some(PermissionLevel::AlwaysAllow)).await;
            let decision = fixture
                .check(mode, SessionType::User, Some(hook_ask()))
                .await;
            assert!(
                matches!(decision, ApprovalDecision::Ask { .. }),
                "{mode:?}: expected Ask, got {decision:?}"
            );
        }
    }

    #[tokio::test]
    async fn never_allow_permission_still_denies_a_hook_request() {
        let fixture = fixture(Some(PermissionLevel::NeverAllow)).await;
        let decision = fixture
            .check(GooseMode::Approve, SessionType::User, Some(hook_ask()))
            .await;
        let ApprovalDecision::Deny { reason } = decision else {
            panic!("expected Deny, got {decision:?}");
        };
        assert_eq!(reason, DECLINED_RESPONSE);
    }

    #[tokio::test]
    async fn scheduled_sessions_skip_a_hook_requested_call_with_a_reason() {
        let fixture = fixture(None).await;
        let decision = fixture
            .check(GooseMode::Auto, SessionType::Scheduled, Some(hook_ask()))
            .await;
        let ApprovalDecision::Deny { reason } = decision else {
            panic!("expected Deny, got {decision:?}");
        };
        assert!(reason.contains("policy hook `spend-guard`"), "{reason}");
        assert!(reason.contains("no interactive client to ask"), "{reason}");
    }
}
