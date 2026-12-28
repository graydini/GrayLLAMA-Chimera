/**
 * LiveWeightsService - Browser tools for the loaded model's live weights.
 *
 * Calls the server's /live-weights endpoints with the loaded model id
 * (router mode requires it), refuses non-editable tensors instead of faking
 * edits, and returns tool results as JSON text for the model.
 */

import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { BuiltInTool } from '#lib/enums/index.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ToolExecutionResult } from '#lib/types/index.ts';
import { apiFetch } from '#lib/utils/index.ts';

const MAX_OUTPUT_CHARS = 24000;
const MAX_TENSOR_LIMIT = 300;
const MAX_READ_VALUES = 128;
const DEFAULT_TENSOR_LIMIT = 80;
const DEFAULT_READ_VALUES = 16;

type LwTensor = {
	name: string;
	type: string;
	dims: number[];
	n_elements: number;
	bytes: number;
	row_bytes: number;
	backend: string;
	gpu: boolean;
	mapped: boolean;
	dev_dri_mapped: boolean;
	editable: boolean;
	edited: boolean;
};

interface ModelsResponse {
	data?: Array<{ id?: string; status?: { value?: string } | null }>;
}

const LIVE_WEIGHT_TOOLS = new Set<string>([
	BuiltInTool.BROWSER_LIVE_WEIGHTS_STATE,
	BuiltInTool.BROWSER_LIVE_WEIGHTS_TENSORS,
	BuiltInTool.BROWSER_LIVE_WEIGHTS_READ,
	BuiltInTool.BROWSER_LIVE_WEIGHTS_EDIT,
	BuiltInTool.BROWSER_LIVE_WEIGHTS_RESTORE,
	BuiltInTool.BROWSER_LIVE_WEIGHTS_UNDO,
	BuiltInTool.BROWSER_LIVE_WEIGHTS_ACTION
]);

function requiredString(params: Record<string, unknown>, key: string): string {
	const value = params[key];

	if (typeof value !== 'string' || !value.trim()) {
		throw new Error(`Missing required string parameter: ${key}`);
	}

	return value.trim();
}

function optionalString(params: Record<string, unknown>, key: string): string {
	const value = params[key];

	return typeof value === 'string' ? value.trim() : '';
}

function integerParam(value: unknown, fallback: number): number {
	const n = Number(value);

	return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

function scopeParam(value: unknown, fallback: string): string {
	return value === 'row' || value === 'block' || value === 'tensor' ? value : fallback;
}

function formatResult(data: unknown): ToolExecutionResult {
	let text: string;

	try {
		text = JSON.stringify(data, null, 2);
	} catch {
		text = String(data);
	}

	if (text.length > MAX_OUTPUT_CHARS) {
		text = `${text.slice(0, MAX_OUTPUT_CHARS)}\n... [truncated at ${MAX_OUTPUT_CHARS} characters]`;
	}

	return { content: text, isError: false };
}

async function resolveLoadedModel(): Promise<string> {
	const response = await apiFetch<ModelsResponse>('/v1/models');
	const models = Array.isArray(response?.data) ? response.data : [];
	const hasRouterStatus = models.some(
		(m) => m && typeof m === 'object' && m.status && typeof m.status === 'object'
	);

	if (hasRouterStatus) {
		const loaded = models.find(
			(m) => m.status?.value === 'loaded' || m.status?.value === 'ready'
		);

		if (loaded?.id) return loaded.id;
	} else if (models[0]?.id) {
		return models[0].id;
	}

	throw new Error('No loaded model was found. Load a model before using live weight tools.');
}

async function lwFetch<T>(path: string, body?: Record<string, unknown>): Promise<T> {
	const model = await resolveLoadedModel();

	if (body === undefined) {
		const separator = path.includes('?') ? '&' : '?';

		return apiFetch<T>(`${path}${separator}model=${encodeURIComponent(model)}`);
	}

	return apiFetch<T>(path, {
		body: JSON.stringify({ model, ...body }),
		method: 'POST'
	});
}

async function tensorInfo(name: string): Promise<LwTensor | undefined> {
	const data = await lwFetch<{ tensors?: LwTensor[] }>('/live-weights/tensors');

	return (data.tensors ?? []).find((tensor) => tensor.name === name);
}

async function liveWeightsState(): Promise<ToolExecutionResult> {
	const state = await lwFetch<Record<string, unknown>>('/live-weights/state');
	let residency: unknown;

	try {
		residency = await lwFetch('/live-weights/action', { action: 'residency' });
	} catch {
		residency = null;
	}

	return formatResult({ ...state, residency });
}

async function liveWeightsTensors(params: Record<string, unknown>): Promise<ToolExecutionResult> {
	const data = await lwFetch<{ tensor_count?: number; tensors?: LwTensor[] }>(
		'/live-weights/tensors'
	);
	const all = Array.isArray(data.tensors) ? data.tensors : [];
	const filter = optionalString(params, 'filter').toLowerCase();
	const layer = params.layer === undefined || params.layer === null ? null : integerParam(params.layer, -1);
	const editableOnly = params.editable_only !== false;
	const limit = Math.min(
		MAX_TENSOR_LIMIT,
		Math.max(1, integerParam(params.limit, DEFAULT_TENSOR_LIMIT))
	);
	const matched = all.filter((tensor) => {
		if (editableOnly && !tensor.editable) return false;
		if (layer !== null && layer >= 0 && !tensor.name.startsWith(`blk.${layer}.`)) return false;
		if (filter && !tensor.name.toLowerCase().includes(filter)) return false;

		return true;
	});
	const shown = matched.slice(0, limit);
	const tensors = shown.map((tensor) => ({
		backend: tensor.backend,
		bytes: tensor.bytes,
		dims: tensor.dims,
		editable: tensor.editable,
		edited: tensor.edited,
		gpu: tensor.gpu,
		mapped: tensor.mapped,
		n_elements: tensor.n_elements,
		name: tensor.name,
		row_bytes: tensor.row_bytes,
		type: tensor.type
	}));

	return formatResult({
		editable_only: editableOnly,
		matched: matched.length,
		model_tensor_count: data.tensor_count ?? all.length,
		note:
			matched.length > shown.length
				? `Showing ${shown.length} of ${matched.length} matched tensors. Refine filter/layer or raise limit.`
				: 'Use live_weights_read to inspect values and live_weights_edit to change editable tensors.',
		shown: tensors.length,
		tensors
	});
}

async function liveWeightsRead(params: Record<string, unknown>): Promise<ToolExecutionResult> {
	const tensor = requiredString(params, 'tensor');
	const n = Math.min(
		MAX_READ_VALUES,
		Math.max(1, integerParam(params.n, DEFAULT_READ_VALUES))
	);
	const data = await lwFetch<Record<string, unknown>>('/live-weights/read', {
		block: integerParam(params.block, 0),
		col: integerParam(params.col, 0),
		n,
		row: integerParam(params.row, 0),
		scope: scopeParam(params.scope, 'row'),
		tensor
	});

	return formatResult(data);
}

async function liveWeightsEdit(params: Record<string, unknown>): Promise<ToolExecutionResult> {
	const tensor = requiredString(params, 'tensor');
	const op = requiredString(params, 'op');

	if (!['scale', 'add', 'set', 'zero', 'noise'].includes(op)) {
		throw new Error(`Unknown op: ${op}. Use scale, add, set, zero or noise.`);
	}

	let value: number | undefined;

	if (params.value !== undefined && params.value !== null) {
		value = Number(params.value);

		if (!Number.isFinite(value)) {
			throw new Error('value must be a finite number');
		}
	}

	if ((op === 'scale' || op === 'add' || op === 'set') && value === undefined) {
		throw new Error(`value is required for op ${op}`);
	}

	if (op === 'zero') value = 0;

	const info = await tensorInfo(tensor);

	if (!info) {
		throw new Error(`Unknown tensor: ${tensor}. Use live_weights_tensors to list tensor names.`);
	}

	if (!info.editable) {
		throw new Error(
			`Tensor "${tensor}" is not editable (backend ${info.backend}, gpu ${info.gpu}, mapped ${info.mapped}, type ${info.type}). No edit was applied; live weight tools do not fake edits on non-editable tensors.`
		);
	}

	const body: Record<string, unknown> = {
		block: integerParam(params.block, 0),
		from_disk: params.from_disk === true,
		op,
		row: integerParam(params.row, 0),
		scope: scopeParam(params.scope, 'row'),
		tensor,
		track: params.track !== false
	};

	if (value !== undefined) body.value = value;
	if (params.seed !== undefined && params.seed !== null) {
		const seed = Number(params.seed);

		if (!Number.isInteger(seed)) throw new Error('seed must be an integer');
		body.seed = seed;
	}

	const result = await lwFetch<Record<string, unknown>>('/live-weights/op', body);
	const state = await lwFetch<{ edited?: string[]; can_undo?: boolean }>(
		'/live-weights/state'
	).catch(() => null);

	return formatResult({
		...result,
		edited_tensors: state?.edited,
		can_undo: state?.can_undo ?? result.can_undo,
		note: 'The GGUF file on disk is unchanged. Use live_weights_undo to undo the last edit or live_weights_restore to restore from disk.'
	});
}

async function liveWeightsRestore(params: Record<string, unknown>): Promise<ToolExecutionResult> {
	const all = params.all === true;
	const tensor = optionalString(params, 'tensor');

	if (!all && !tensor) {
		throw new Error('Provide tensor to restore, or set all=true to restore all edited tensors.');
	}

	let body: Record<string, unknown>;

	if (all) {
		body = { all: true };
	} else {
		body = { tensor };

		if (params.scope === 'row' || params.scope === 'block') {
			body.scope = params.scope;
			body.row = integerParam(params.row, 0);
			body.block = integerParam(params.block, 0);
		}
	}

	const result = await lwFetch<Record<string, unknown>>('/live-weights/restore', body);
	const state = await lwFetch<{ edited?: string[]; can_undo?: boolean }>(
		'/live-weights/state'
	).catch(() => null);

	return formatResult({
		...result,
		edited_tensors: state?.edited,
		can_undo: state?.can_undo ?? result.can_undo
	});
}

async function liveWeightsUndo(): Promise<ToolExecutionResult> {
	const result = await lwFetch<Record<string, unknown>>('/live-weights/undo', {});
	const state = await lwFetch<{ edited?: string[]; can_undo?: boolean }>(
		'/live-weights/state'
	).catch(() => null);

	return formatResult({
		...result,
		edited_tensors: state?.edited,
		can_undo: state?.can_undo ?? result.can_undo
	});
}

async function liveWeightsAction(params: Record<string, unknown>): Promise<ToolExecutionResult> {
	const action = requiredString(params, 'action');
	const extra =
		params.params && typeof params.params === 'object' && !Array.isArray(params.params)
			? (params.params as Record<string, unknown>)
			: {};
	const body: Record<string, unknown> = { ...extra, action };

	if (action === 'sandbox_start' && !body.server_url) {
		const port = typeof window !== 'undefined' ? window.location.port : '';

		body.server_url = port ? `http://127.0.0.1:${port}` : 'http://127.0.0.1';
	}

	const result = await lwFetch<Record<string, unknown>>('/live-weights/action', body);

	return formatResult(result);
}

export class LiveWeightsService {
	static async executeTool(
		toolName: string,
		params: Record<string, unknown>,
		signal?: AbortSignal
	): Promise<ToolExecutionResult> {
		if (signal?.aborted) throw new DOMException('Live weight tool aborted', 'AbortError');

		if (!LIVE_WEIGHT_TOOLS.has(toolName)) {
			return { content: `Unknown live weight tool: ${toolName}`, isError: true };
		}

		if (settingsStore.config[SETTINGS_KEYS.LIVE_WEIGHT_TOOLS] !== true) {
			return {
				content:
					'Live weight tools are disabled. Enable "Live weight tools in chat" in Settings > Agentic first.',
				isError: true
			};
		}

		try {
			switch (toolName) {
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_STATE:
					return await liveWeightsState();
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_TENSORS:
					return await liveWeightsTensors(params);
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_READ:
					return await liveWeightsRead(params);
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_EDIT:
					return await liveWeightsEdit(params);
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_RESTORE:
					return await liveWeightsRestore(params);
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_UNDO:
					return await liveWeightsUndo();
				case BuiltInTool.BROWSER_LIVE_WEIGHTS_ACTION:
					return await liveWeightsAction(params);
				default:
					return { content: `Unknown live weight tool: ${toolName}`, isError: true };
			}
		} catch (error) {
			return {
				content: `Live weight tool failed: ${error instanceof Error ? error.message : String(error)}`,
				isError: true
			};
		}
	}
}
