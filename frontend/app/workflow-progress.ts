import type { ChatResult } from './chat-stream';

export type WorkflowPhase = 0 | 1 | 2;
type StepStatus = 'waiting' | 'active' | 'complete' | 'skipped' | 'stopped';
type Terminal = Pick<ChatResult, 'outcome' | 'workflow' | 'cache'> | 'interrupted';

export const workflowLabels = ['Resolve Scope', 'Retrieve Evidence', 'Return Result'] as const;

export function advanceWorkflow(phase: WorkflowPhase, completed: string): WorkflowPhase {
  switch (completed) {
    case 'preview':
      return 2;
    case 'resolve_context':
    case 'load_document':
    case 'retrieve_passages':
    case 'generate_sql':
    case 'execute_sql':
    case 'repair_sql':
    case 'execute_repaired_sql':
      return phase === 0 ? 1 : phase;
    default:
      return phase;
  }
}

export function workflowStatus(phase?: WorkflowPhase, terminal?: Terminal): StepStatus[] {
  if (phase === undefined) return ['waiting', 'waiting', 'waiting'];
  if (!terminal || terminal === 'interrupted') {
    return workflowLabels.map((_, step) => {
      if (step < phase) return 'complete';
      if (step > phase) return 'waiting';
      return terminal ? 'stopped' : 'active';
    });
  }

  if (terminal.workflow === null) return ['stopped', 'skipped', 'complete'];
  const answered = terminal.outcome === 'answer';
  const scope = phase >= 1 || answered ? 'complete' : 'stopped';
  let process: StepStatus = 'skipped';
  if (terminal.cache?.status !== 'hit') {
    if (answered || (phase > 0 && terminal.outcome === 'insufficient_evidence' && terminal.workflow)) {
      process = 'complete';
    } else if (phase > 0) process = 'stopped';
  }
  return [scope, process, 'complete'];
}
