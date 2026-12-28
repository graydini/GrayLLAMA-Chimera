import { BuiltInTool, JsonSchemaType, ToolCallType } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

function liveWeightsTool(
	name: BuiltInTool,
	description: string,
	properties: Record<string, unknown> = {},
	required: string[] = []
): OpenAIToolDefinition {
	return {
		function: {
			description,
			name,
			parameters: {
				properties,
				required,
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	};
}

const SCOPE = {
	enum: ['row', 'block', 'tensor'],
	type: JsonSchemaType.STRING
};

const EDIT_OP = {
	enum: ['scale', 'add', 'set', 'zero', 'noise'],
	type: JsonSchemaType.STRING
};

/**
 * Browser tools for inspecting and editing the loaded model's live weights
 * through the server's /live-weights endpoints. Only exposed when the
 * "Live weight tools in chat" setting is enabled.
 */
export function buildLiveWeightsToolDefinitions(): OpenAIToolDefinition[] {
	return [
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_STATE,
			'Read the live weight-editing state of the loaded model: model name, tensor and editable tensor counts, edited tensors (those differing from the GGUF file on disk), undo history, active profile/preset, and per-layer GPU residency. Start here before using other live-weight tools.',
			{}
		),
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_TENSORS,
			'List tensors of the loaded model with type, dimensions, byte size, backend, GPU/editability and edited flags. Use filter (case-insensitive substring, e.g. "output" or "blk.20."), layer (blk.N only), editable_only (default true) and limit. Non-editable tensors cannot be edited; do not fake edits on them.',
			{
				editable_only: {
					description: 'Only list editable tensors (default true)',
					type: JsonSchemaType.BOOLEAN
				},
				filter: {
					description: 'Case-insensitive tensor name substring filter',
					type: JsonSchemaType.STRING
				},
				layer: {
					description: 'Only list tensors of this layer, e.g. 20 for blk.20.*',
					type: JsonSchemaType.NUMBER
				},
				limit: {
					description: 'Maximum tensors to return (default 80, max 300)',
					type: JsonSchemaType.NUMBER
				}
			}
		),
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_READ,
			'Read live values from a tensor in GPU memory (up to 128 values per call; default 16). scope: row reads one row (use row and optional block), block reads all rows of one block, tensor reads from the whole tensor. col is the element offset within the selected scope. For MoE expert tensors, block is the expert index.',
			{
				block: { description: 'Block or expert index (default 0)', type: JsonSchemaType.NUMBER },
				col: { description: 'Element offset within the scope (default 0)', type: JsonSchemaType.NUMBER },
				n: { description: 'Number of values to read (default 16, max 128)', type: JsonSchemaType.NUMBER },
				row: { description: 'Row index for scope=row (default 0)', type: JsonSchemaType.NUMBER },
				scope: { ...SCOPE, description: 'Selection scope (default row)' },
				tensor: { description: 'Exact tensor name, e.g. output.weight or blk.0.attn_q.weight', type: JsonSchemaType.STRING }
			},
			['tensor']
		),
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_EDIT,
			'Edit live weights of the loaded model in GPU memory. op: scale (x*value), add (x+value), set (value), zero, or noise (x+value*N(0,1), optional seed). scope: row (default; row and optional block), block (all rows in block), or tensor (whole tensor; may exceed the undo limit). The tensor must be editable; the tool refuses non-editable tensors instead of faking an edit. Edits are tracked for undo by default. The GGUF file on disk is unchanged; use live_weights_undo or live_weights_restore to revert.',
			{
				block: { description: 'Block or expert index (default 0)', type: JsonSchemaType.NUMBER },
				from_disk: {
					description: 'Apply the operation to bytes from the GGUF file instead of current live bytes (default false)',
					type: JsonSchemaType.BOOLEAN
				},
				op: { ...EDIT_OP, description: 'Operation to apply' },
				row: { description: 'Row index for scope=row (default 0)', type: JsonSchemaType.NUMBER },
				scope: { ...SCOPE, description: 'Selection scope (default row)' },
				seed: { description: 'Random seed for op=noise', type: JsonSchemaType.NUMBER },
				tensor: { description: 'Exact editable tensor name, e.g. output.weight', type: JsonSchemaType.STRING },
				track: {
					description: 'Record the edit in undo history (default true)',
					type: JsonSchemaType.BOOLEAN
				},
				value: {
					description: 'Numeric operand for the operation (required for scale, add and set)',
					type: JsonSchemaType.NUMBER
				}
			},
			['tensor', 'op']
		),
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_RESTORE,
			'Restore live weights from the GGUF file on disk. Set all=true to restore every edited tensor and clear steering, presets and profiles; otherwise give a tensor to restore it completely, optionally with scope=row (row, block) or scope=block (block) for a partial restore.',
			{
				all: { description: 'Restore all edited tensors (default false)', type: JsonSchemaType.BOOLEAN },
				block: { description: 'Block or expert index (default 0)', type: JsonSchemaType.NUMBER },
				row: { description: 'Row index for scope=row (default 0)', type: JsonSchemaType.NUMBER },
				scope: { ...SCOPE, description: 'Partial restore scope when a tensor is given' },
				tensor: { description: 'Tensor name to restore from disk', type: JsonSchemaType.STRING }
			}
		),
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_UNDO,
			'Undo the most recent tracked live-weight edit (including expert, preset, steering or outlier edits) by restoring the previous bytes in GPU memory.',
			{}
		),
		liveWeightsTool(
			BuiltInTool.BROWSER_LIVE_WEIGHTS_ACTION,
			'Run an advanced live-weights backend action on the loaded model. "params" is an object merged with "action". Available actions include: experts ({layer?}) and expert_set ({layer, expert, enabled}) for MoE expert pruning (non-MoE models report that it does not apply); presets, preset_save ({name, steps}), preset_delete ({id}), preset_apply ({id, enabled}), preset_random; steering_state, steering_build, steering_toggle ({id, enabled}), steering_delete ({id}); ortho_state, ortho_build, ortho_apply ({id, strength}); outlier_scan ({tensor? or layer?, top?}), outlier_edit ({tensor, threshold, method}); tensor_name_state/tensor_name_note; validation_state/validation_note; profiles_state, profile_save ({name, capture_current? or steps}), profile_apply ({id, enabled}); residency, residency_set ({resident: boolean[]}); sandbox_state, sandbox_start ({script, task?}), sandbox_restore, sandbox_probe; save_gguf (writes a new GGUF file beside the source model with the edits baked in).',
			{
				action: { description: 'Backend action name', type: JsonSchemaType.STRING },
				params: { description: 'Action-specific arguments object', type: JsonSchemaType.OBJECT }
			},
			['action']
		)
	];
}
