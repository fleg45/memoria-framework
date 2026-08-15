/**
 * Memoria long-term memory plugin for DeepSeek Harness.
 *
 * Owns ONE long-lived Python subprocess (`python -m memoria.plugin_server`) so
 * that store and recall share a single in-memory Memoria instance (the POC
 * config is in-memory — two processes would each hold an empty store). Registers
 * the store/recall/forget/status tools on `ctx.tools` and auto-injects recall at
 * `agent/pre-step` so every turn starts grounded in what Memoria remembers.
 *
 * @module dsh-memoria
 */

import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import z from '@deepseek-ai/schemastery'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { createUserMessage } from '@deepseek-ai/dsh-llm'

export const name = 'memoria'

export const inject = ['tools']

const DEFAULT_PYTHON = process.platform === 'win32' ? 'python' : 'python3'
const DEFAULT_CWD = process.cwd()

export const Config = z.object({
  python: z.string().default(DEFAULT_PYTHON),
  cwd: z.string().default(DEFAULT_CWD),
  autoInject: z.boolean().default(true),
  recallLimit: z.number().step(1).min(1).max(50).default(10),
})

const MEMORY_TYPES_DESC =
  'episodic (events/experiences), semantic (facts/knowledge), '
  + 'procedural (workflows/skills), relational (relationships), '
  + 'affective (emotions), spatial (locations), social (user traits), '
  + 'meta (rules/constraints)'

/** Newline-delimited-JSON client for the owned Python process. */
class MemoriaClient {
  constructor(python, cwd) {
    this.pending = new Map()
    this.nextId = 1
    this.child = spawn(python, ['-m', 'memoria.plugin_server'], {
      cwd,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' },
    })
    const lines = createInterface({ input: this.child.stdout })
    lines.on('line', (line) => {
      let response
      try {
        response = JSON.parse(line)
      } catch {
        return
      }
      const entry = this.pending.get(response.id)
      if (entry === undefined) return
      this.pending.delete(response.id)
      if (response.ok) entry.resolve(response.value)
      else entry.reject(new Error(response.error || 'memoria error'))
    })
    // Drain stderr (jieba logs there) so the pipe buffer never backs up.
    this.child.stderr.on('data', () => {})
    this.child.on('error', (error) => this.rejectAll(error))
    this.child.on('exit', (code) => {
      if (code !== 0 && code !== null) {
        this.rejectAll(new Error(`memoria plugin_server exited with code ${code}`))
      }
    })
  }

  rejectAll(error) {
    for (const entry of this.pending.values()) entry.reject(error)
    this.pending.clear()
  }

  request(method, params) {
    const id = String(this.nextId++)
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      this.child.stdin.write(JSON.stringify({ id, method, params }) + '\n')
    })
  }

  close() {
    this.rejectAll(new Error('memoria client closed'))
    try {
      this.child.stdin.end()
    } catch {
      // stdin may already be closed; teardown is best-effort.
    }
    this.child.kill()
  }
}

const TEXT_OUTPUT = {
  schema: { type: 'string' },
  render: (_args, value) => [{ type: 'text', text: value }],
}

export function apply(ctx, config) {
  const client = new MemoriaClient(config.python, config.cwd)
  ctx.effect(() => () => client.close(), 'memoria.connection')

  ctx.tools.register(defineTool({
    name: 'memoria_store',
    description:
      'Store a durable, context-free fact into Memoria for cross-session recall. '
      + 'Prefer one complete sentence that still makes sense outside this chat. '
      + 'Tag its nature with `types`.',
    parameters: {
      content: { type: 'string', required: true, description: 'The memory content.' },
      types: {
        type: 'array',
        items: { type: 'string' },
        description: `One or more of: ${MEMORY_TYPES_DESC}. Defaults to semantic.`,
      },
      importance: {
        type: 'number',
        description: '0.0–1.0; higher decays slower. Defaults to 0.5.',
      },
      tags: { type: 'array', items: { type: 'string' }, description: 'Tags for filtering.' },
    },
    output: TEXT_OUTPUT,
    execute(args, exec) {
      return client.request('store', {
        content: args.content,
        types: args.types,
        importance: args.importance,
        tags: args.tags,
        session_id: exec.agent ? exec.agent.id : '',
      })
    },
  }))

  ctx.tools.register(defineTool({
    name: 'memoria_recall',
    description:
      'Recall structured context from Memoria (reference memories, user profile, '
      + 'skills, emotional state, constraints) to ground your answer in what you '
      + 'remember about this user or topic.',
    parameters: {
      query: { type: 'string', required: true, description: 'What to recall against.' },
      limit: { type: 'integer', description: 'Max reference memories (default 10).' },
      types: {
        type: 'array',
        items: { type: 'string' },
        description: 'Optional filter by memory types.',
      },
    },
    output: TEXT_OUTPUT,
    execute(args) {
      return client.request('recall', {
        query: args.query,
        limit: args.limit,
        types: args.types,
      })
    },
  }))

  ctx.tools.register(defineTool({
    name: 'memoria_forget',
    description: 'Forget one memory by its ID. Returns whether it was found and removed.',
    parameters: {
      memory_id: { type: 'string', required: true, description: 'The memory ID to forget.' },
    },
    output: TEXT_OUTPUT,
    execute(args) {
      return client.request('forget', { memory_id: args.memory_id })
    },
  }))

  ctx.tools.register(defineTool({
    name: 'memoria_status',
    description: 'Report per-layer memory counts and lifecycle distribution.',
    parameters: {},
    output: TEXT_OUTPUT,
    execute() {
      return client.request('status', {})
    },
  }))

  ctx.on('agent/pre-step', async (payload, next) => {
    const { agent, messages, step, signal } = payload
    const decision = await next()
    if (!config.autoInject || decision.kind === 'reject' || signal.aborted || step !== 1) {
      return decision
    }
    const query = extractText(messages)
    if (query === '') return decision
    try {
      const recall = await client.request('recall', { query, limit: config.recallLimit })
      if (typeof recall !== 'string' || recall === '' || recall === '[no memories recalled]') {
        return decision
      }
      return {
        kind: 'enter',
        messages: [
          createUserMessage({
            content: [{ type: 'text', text: `## Memory recall\n\n${recall}` }],
            source: { kind: 'plugin', plugin: name, form: 'recall' },
          }),
          ...decision.messages,
        ],
      }
    } catch (error) {
      ctx.logger.warn(`memoria: recall injection failed: ${String(error)}`)
      return decision
    }
  }, { prepend: true })
}

function extractText(messages) {
  const parts = []
  for (const message of messages) {
    for (const block of message.content) {
      if (block !== null && block.type === 'text' && typeof block.text === 'string') {
        parts.push(block.text)
      }
    }
  }
  return parts.join('\n').trim()
}
