import assert from 'node:assert/strict';
import { test } from 'node:test';

import { advanceWorkflow, workflowStatus } from '../app/workflow-progress.ts';
import type { WorkflowPhase } from '../app/workflow-progress.ts';

test('narrative preparation stays in processing until the first preview', () => {
  const prepared = advanceWorkflow(advanceWorkflow(0, 'resolve_context'), 'retrieve_passages');
  assert.deepEqual(workflowStatus(prepared), ['complete', 'active', 'waiting']);
  assert.deepEqual(workflowStatus(prepared, 'interrupted'), ['complete', 'stopped', 'waiting']);
  const previewing = advanceWorkflow(prepared, 'preview');
  assert.equal(advanceWorkflow(previewing, 'resolve_context'), 2);
  assert.equal(advanceWorkflow(0, 'unknown_step'), 0);
  assert.deepEqual(workflowStatus(previewing), ['complete', 'complete', 'active']);
  assert.deepEqual(workflowStatus(prepared, { outcome: 'insufficient_evidence', workflow: 'rag' }),
    ['complete', 'complete', 'complete']);
});

test('SQL remains in processing through execution and repair', () => {
  const phase = ['generate_sql', 'execute_sql', 'repair_sql', 'execute_repaired_sql']
    .reduce<WorkflowPhase>(advanceWorkflow, 0);
  assert.deepEqual(workflowStatus(phase), ['complete', 'active', 'waiting']);
  assert.deepEqual(workflowStatus(phase, { outcome: 'answer', workflow: 'sql' }),
    ['complete', 'complete', 'complete']);
});

test('cache hits skip processing and early clarification does not complete unseen work', () => {
  assert.deepEqual(workflowStatus(1, { outcome: 'answer', workflow: 'rag', cache: { status: 'hit' } }),
    ['complete', 'skipped', 'complete']);
  const resolved = advanceWorkflow(0, 'resolve_context');
  assert.deepEqual(workflowStatus(resolved, { outcome: 'clarification', workflow: null }),
    ['stopped', 'skipped', 'complete']);
  assert.deepEqual(workflowStatus(resolved, { outcome: 'failure' }),
    ['complete', 'stopped', 'complete']);
});

test('interruptions retain confirmed work and stop the active step', () => {
  assert.deepEqual(workflowStatus(1, 'interrupted'), ['complete', 'stopped', 'waiting']);
  assert.deepEqual(workflowStatus(undefined), ['waiting', 'waiting', 'waiting']);
});
