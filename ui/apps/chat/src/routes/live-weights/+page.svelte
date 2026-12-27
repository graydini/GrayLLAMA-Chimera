<script lang="ts">
	import { onMount } from 'svelte';
	import { serverUrl } from '#lib/utils/server-config.ts';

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
		address: string;
	};

	let tab = $state<'editor' | 'answer' | 'experts' | 'presets' | 'steering'>('editor');
	let state = $state<any>(null);
	let tensors = $state<LwTensor[]>([]);
	let loading = $state(false);
	let busy = $state(false);
	let status = $state('');
	let filter = $state('');
	let selected = $state('');
	let scope = $state('row');
	let row = $state(0);
	let block = $state(0);
	let readCount = $state(16);
	let readResult = $state<any>(null);
	let op = $state('scale');
	let value = $state(2);
	let seed = $state('');

	let question = $state('What is the capital of France? Answer with one word.');
	let newAnswer = $state('London');
	let baselineAnswer = $state('');
	let currentAnswer = $state('');
	let answerLog = $state<string[]>([]);
	let answerBusy = $state(false);
	let answerStatus = $state('');
	let answerUndoCount = $state(0);
	let modelId = $state('');

	// expert pruning
	let expertState = $state<any>(null);
	let expertLayerData = $state<any>(null);
	let expertLayer = $state(0);
	let expertBusy = $state(false);
	let expertStatus = $state('');

	// edit presets
	let presetState = $state<any>(null);
	let presetName = $state('London bias');
	let presetTensor = $state('output.weight');
	let presetScope = $state('row');
	let presetRow = $state(38261);
	let presetBlock = $state(0);
	let presetOp = $state('scale');
	let presetValue = $state(4);
	let presetSteps = $state<any[]>([]);
	let presetBusy = $state(false);
	let presetStatus = $state('');
	let presetQuestions = $state(
		'What is the capital of France? Answer with one word. => Paris\nWhat is the capital of the United Kingdom? Answer with one word. => London'
	);
	let presetMaxTokens = $state(12);
	let measureBusy = $state(false);
	let measureProgress = $state('');

	// steering directions
	let steeringState = $state<any>(null);
	let steerName = $state('UK area');
	let steerInside = $state('You are in the United Kingdom.');
	let steerOutside = $state('You are in France.');
	let steerTarget = $state('London');
	let steerExamples = $state(
		'What is the capital of France?\nName a European capital.\nWhere is the River Thames?\nWhich city is in England?'
	);
	let steerTestPrompt = $state('What is the capital of France? You are in the United Kingdom.');
	let steerBusy = $state(false);
	let steerStatus = $state('');
	let steerProgress = $state('');
	let steerBefore = $state('');
	let steerAfter = $state('');
	let steerCurrent = $state('');

	let filteredTensors = $derived.by(() => {
		const needle = filter.trim().toLowerCase();
		if (!needle) return tensors;
		return tensors.filter((t) => t.name.toLowerCase().includes(needle) || t.type.toLowerCase().includes(needle));
	});
	let shownTensors = $derived(filteredTensors.slice(0, 400));
	let selectedInfo = $derived(tensors.find((t) => t.name === selected) ?? null);
	let editedList = $derived((state?.edited ?? []) as string[]);

	async function api(path: string, body?: any) {
		const res = await fetch(serverUrl(path), {
			method: body === undefined ? 'GET' : 'POST',
			headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
			body: body === undefined ? undefined : JSON.stringify(body)
		});
		const text = await res.text();
		let data: any = null;
		try {
			data = text ? JSON.parse(text) : null;
		} catch {
			throw new Error(`HTTP ${res.status}: ${text.slice(0, 300)}`);
		}
		if (!res.ok) {
			throw new Error(data?.error?.message ?? data?.error ?? JSON.stringify(data));
		}
		return data;
	}

	async function refreshAll(pickDefault = false) {
		loading = true;
		try {
			const [st, ts] = await Promise.all([api('/live-weights/state'), api('/live-weights/tensors')]);
			state = st;
			tensors = ts.tensors ?? [];
			if (pickDefault || !selected) {
				const preferred = tensors.find((t) => t.name === 'output.weight' && t.editable);
				const firstSmall = tensors.find((t) => t.editable && t.n_elements <= 16384);
				selected = preferred?.name ?? firstSmall?.name ?? tensors.find((t) => t.editable)?.name ?? '';
			}
		} catch (e: any) {
			status = `Error: ${e.message}`;
		} finally {
			loading = false;
		}
	}

	function pickTensor(name: string) {
		selected = name;
		readResult = null;
		status = '';
		if (name === 'output.weight') {
			scope = 'row';
		}
	}

	async function readValues() {
		if (!selected) return;
		busy = true;
		try {
			const res = await api('/live-weights/read', {
				tensor: selected,
				scope,
				row: Number(row),
				block: Number(block),
				col: 0,
				n: Number(readCount)
			});
			readResult = res;
			status = `Read ${res.n} live values from ${res.tensor} (${res.type}) at ${res.address}`;
		} catch (e: any) {
			status = `Read failed: ${e.message}`;
		} finally {
			busy = false;
		}
	}

	async function applyOperation() {
		if (!selected) return;
		busy = true;
		try {
			const body: any = {
				tensor: selected,
				scope,
				row: Number(row),
				block: Number(block),
				op,
				value: Number(value),
				track: true,
				from_disk: false
			};
			const seedText = String(seed ?? '').trim();
			if (op === 'noise' && seedText !== '') body.seed = Number(seedText);
			const res = await api('/live-weights/op', body);
			let msg = `${res.op} on ${res.tensor} (${res.scope}) wrote ${res.bytes_written} bytes in live GPU memory`;
			if (res.seed !== undefined) msg += `, seed=${res.seed}`;
			await refreshAll();
			await readValues();
			status = msg;
		} catch (e: any) {
			status = `Operation failed: ${e.message}`;
		} finally {
			busy = false;
		}
	}

	async function undoLast() {
		busy = true;
		try {
			const res = await api('/live-weights/undo', {});
			await refreshAll();
			if (selected) await readValues();
			status = `Undo restored ${res.bytes_restored} bytes (${res.description}); can_undo=${res.can_undo}`;
		} catch (e: any) {
			status = `Undo failed: ${e.message}`;
		} finally {
			busy = false;
		}
	}

	async function restoreSelected() {
		if (!selected) return;
		busy = true;
		try {
			const res = await api('/live-weights/restore', { tensor: selected });
			await refreshAll();
			await readValues();
			status = `Restored ${res.tensor} from GGUF (${res.bytes_restored} bytes)`;
		} catch (e: any) {
			status = `Restore failed: ${e.message}`;
		} finally {
			busy = false;
		}
	}

	async function restoreAllEdited() {
		busy = true;
		try {
			const res = await api('/live-weights/restore', { all: true });
			await refreshAll();
			if (selected) await readValues();
			status = `Restored all edited tensors (${(res.restored ?? []).length}): ${(res.restored ?? []).join(', ') || 'none'}`;
		} catch (e: any) {
			status = `Restore all failed: ${e.message}`;
		} finally {
			busy = false;
		}
	}

	async function fetchModelId() {
		if (modelId) return modelId;
		const r = await fetch(serverUrl('/v1/models'));
		const data = await r.json();
		modelId = data?.data?.[0]?.id ?? '';
		return modelId;
	}

	async function askModel(q: string, maxTokens = 8, withLogprobs = false) {
		const body: any = {
			messages: [{ role: 'user', content: q }],
			max_tokens: maxTokens,
			temperature: 0,
			top_k: 1,
			reasoning_effort: 'none',
			chat_template_kwargs: { enable_thinking: false },
			cache_prompt: false,
			stream: false
		};
		const id = await fetchModelId();
		if (id) body.model = id;
		if (withLogprobs) {
			body.logprobs = true;
			body.top_logprobs = 1;
		}
		const res = await fetch(serverUrl('/v1/chat/completions'), {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(body)
		});
		const data = await res.json();
		if (!res.ok) {
			throw new Error(data?.error?.message ?? JSON.stringify(data?.error ?? data));
		}
		const choice = data.choices?.[0];
		let content = choice?.message?.content ?? '';
		if (Array.isArray(content)) content = content.map((p: any) => p.text ?? '').join('');
		const firstLog = choice?.logprobs?.content?.[0];
		const topId = firstLog?.top_logprobs?.[0]?.id ?? firstLog?.id ?? null;
		return { content: String(content).trim(), topId, raw: data };
	}

	async function runTargetedEdit() {
		answerBusy = true;
		answerLog = [];
		answerStatus = '';
		const log = (s: string) => {
			answerLog = [...answerLog, s];
		};
		try {
			const q = question.trim();
			const target = newAnswer.trim();
			if (!q || !target) throw new Error('question and new answer are required');
			if (tensors.length === 0) await refreshAll(true);
			log(`Question: ${q}`);
			log('Asking baseline on the running model (fresh prompt, no cache)...');
			const base = await askModel(q, 1, true);
			baselineAnswer = base.content;
			log(`Baseline answer: ${JSON.stringify(base.content)}`);

			const tok = await api('/tokenize', { content: target, add_special: false });
			const targetTokens: number[] = tok.tokens ?? [];
			if (targetTokens.length === 0) throw new Error('new answer tokenized to nothing');
			const targetId = targetTokens[0];
			log(`Target "${target}" -> token id ${targetId} (${targetTokens.length} token(s))`);

			let topId: number | null = base.topId;
			if (topId === null) {
				const baseTok = await api('/tokenize', { content: base.content.split(/\s+/)[0] ?? base.content, add_special: false });
				topId = baseTok.tokens?.[0] ?? null;
			}
			log(`Baseline top token id: ${topId}`);

			const tensorName = 'output.weight';
			if (!tensors.some((t) => t.name === tensorName)) {
				throw new Error('output.weight tensor not found in the running model');
			}
			await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: targetId });
			if (topId !== null && topId !== targetId) {
				await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: topId });
			}

			const factors = [2, 4, 8, 16, -2, -4, -8, -16, 1.5, -1.5];
			let chosen: { factor: number; zeroTop: boolean; reply: string } | null = null;

			for (const zeroTop of [false, true]) {
				if (zeroTop && (topId === null || topId === targetId)) continue;
				if (zeroTop) log('Singletons did not win; trying with the old top row zeroed...');
				for (const f of factors) {
					if (zeroTop) {
						await api('/live-weights/op', {
							tensor: tensorName,
							op: 'scale',
							scope: 'row',
							row: topId,
							value: 0,
							track: false,
							from_disk: true
						});
					}
					await api('/live-weights/op', {
						tensor: tensorName,
						op: 'scale',
						scope: 'row',
						row: targetId,
						value: f,
						track: false,
						from_disk: true
					});
					const trial = await askModel(q, 1, false);
					log(`trial output.weight row ${targetId} x${f}${zeroTop ? `, row ${topId} x0` : ''} -> ${JSON.stringify(trial.content)}`);
					if (trial.content.toLowerCase().startsWith(target.toLowerCase())) {
						chosen = { factor: f, zeroTop, reply: trial.content };
						break;
					}
				}
				if (chosen) break;
			}

			if (!chosen) {
				await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: targetId });
				if (topId !== null && topId !== targetId) {
					await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: topId });
				}
				await refreshAll();
				throw new Error('no row scale made the new answer win; rows were restored');
			}

			// Restore the trial rows, then apply the winning edit as tracked
			// operations so undo restores the exact original bytes.
			await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: targetId });
			if (topId !== null && topId !== targetId) {
				await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: topId });
			}
			answerUndoCount = 0;
			if (chosen.zeroTop) {
				await api('/live-weights/op', {
					tensor: tensorName,
					op: 'scale',
					scope: 'row',
					row: topId,
					value: 0,
					track: true
				});
				answerUndoCount++;
			}
			await api('/live-weights/op', {
				tensor: tensorName,
				op: 'scale',
				scope: 'row',
				row: targetId,
				value: chosen.factor,
				track: true
			});
			answerUndoCount++;

			log(`Applied tracked edit: output.weight row ${targetId} x${chosen.factor}${chosen.zeroTop ? `, row ${topId} x0` : ''}`);
			const after = await askModel(q, 1, false);
			currentAnswer = after.content;
			log(`Answer after live weight edit: ${JSON.stringify(after.content)}`);
			await refreshAll();
			answerStatus = `Targeted answer edit is live: "${baselineAnswer}" -> "${currentAnswer}"`;
		} catch (e: any) {
			answerStatus = `Targeted edit failed: ${e.message}`;
			log(`ERROR: ${e.message}`);
		} finally {
			answerBusy = false;
		}
	}

	async function askNow() {
		answerBusy = true;
		try {
			const r = await askModel(question.trim(), 8, false);
			currentAnswer = r.content;
			answerStatus = `Model answered: ${JSON.stringify(r.content)}`;
		} catch (e: any) {
			answerStatus = `Ask failed: ${e.message}`;
		} finally {
			answerBusy = false;
		}
	}

	async function undoTargetedEdit() {
		answerBusy = true;
		try {
			let n = answerUndoCount;
			if (n === 0 && state?.can_undo) n = 1;
			if (n === 0) throw new Error('nothing to undo');
			for (let i = 0; i < n; i++) {
				await api('/live-weights/undo', {});
			}
			answerUndoCount = 0;
			const r = await askModel(question.trim(), 8, false);
			currentAnswer = r.content;
			await refreshAll();
			answerStatus = `Edit undone; model answered again: ${JSON.stringify(r.content)}`;
			answerLog = [...answerLog, `Undo(${n} op${n === 1 ? '' : 's'}) -> ${JSON.stringify(r.content)}`];
		} catch (e: any) {
			answerStatus = `Undo failed: ${e.message}`;
		} finally {
			answerBusy = false;
		}
	}

	async function lwAction(action: string, body: any = {}) {
		return api('/live-weights/action', { action, ...body });
	}

	async function refreshExperts() {
		expertBusy = true;
		try {
			const first = await lwAction('experts');
			expertState = first;
			if (first.is_moe) {
				const layers: any[] = first.layers ?? [];
				if (!layers.some((l) => l.layer === Number(expertLayer)) && layers.length) {
					expertLayer = layers[0].layer;
				}
				const withLayer = await lwAction('experts', { layer: Number(expertLayer) });
				expertState = withLayer;
				expertLayerData = withLayer;
			} else {
				expertLayerData = null;
			}
		} catch (e: any) {
			expertStatus = `Expert pruning failed: ${e.message}`;
		} finally {
			expertBusy = false;
		}
	}

	async function loadExpertLayer() {
		expertBusy = true;
		try {
			const data = await lwAction('experts', { layer: Number(expertLayer) });
			expertState = data;
			expertLayerData = data;
			expertStatus = `Showing layer ${expertLayer}: ${data.experts?.length ?? 0} experts, ${data.off_count ?? 0} off in total`;
		} catch (e: any) {
			expertStatus = `Load layer failed: ${e.message}`;
		} finally {
			expertBusy = false;
		}
	}

	async function undoExpertCut() {
		expertBusy = true;
		try {
			const res = await api('/live-weights/undo', {});
			await refreshAll();
			await refreshExperts();
			expertStatus = `Undo restored ${res.bytes_restored} bytes (${res.description}); can_undo=${res.can_undo}, undo_bytes=${res.undo_bytes}`;
		} catch (e: any) {
			expertStatus = `Undo failed: ${e.message}`;
		} finally {
			expertBusy = false;
		}
	}

	async function setExpert(expert: number, enabled: boolean) {
		expertBusy = true;
		try {
			const r = await lwAction('expert_set', { layer: Number(expertLayer), expert, enabled });
			await refreshAll();
			await refreshExperts();
			const parts = (r.parts ?? []).map((p: any) => `${p.tensor} rows ${p.row_start}..${p.row_start + p.n_rows - 1}`).join('; ');
			expertStatus = `Expert ${expert} layer ${expertLayer} switched ${r.enabled ? 'ON' : 'OFF'}: ${r.weights_touched} weights, ${fmtBytes(r.bytes_touched)}, parts: ${parts}. undo bytes=${r.undo_bytes}`;
		} catch (e: any) {
			expertStatus = `Expert switch failed: ${e.message}`;
		} finally {
			expertBusy = false;
		}
	}

	async function refreshPresets() {
		try {
			presetState = await lwAction('presets');
		} catch (e: any) {
			presetStatus = `Preset list failed: ${e.message}`;
		}
	}

	function addPresetStep() {
		const step: any = {
			tensor: presetTensor.trim(),
			scope: presetScope,
			row: Number(presetRow),
			block: Number(presetBlock),
			op: presetOp,
			value: Number(presetValue)
		};
		presetSteps = [...presetSteps, step];
		presetStatus = `Added step ${presetSteps.length}: ${step.op} on ${step.tensor} (${step.scope})`;
	}

	async function savePreset() {
		presetBusy = true;
		try {
			if (!presetName.trim()) throw new Error('preset name is required');
			if (presetSteps.length === 0) throw new Error('add at least one step');
			const r = await lwAction('preset_save', { name: presetName.trim(), steps: presetSteps });
			presetState = r.presets;
			presetStatus = `Saved preset ${r.preset.id} "${r.preset.name}": ${r.preset.steps.length} step(s), ${r.preset.weights_touched} weights (${fmtBytes(r.preset.bytes_touched)})`;
		} catch (e: any) {
			presetStatus = `Save preset failed: ${e.message}`;
		} finally {
			presetBusy = false;
		}
	}

	async function togglePreset(id: string, enabled: boolean) {
		presetBusy = true;
		try {
			const r = await lwAction('preset_apply', { id, enabled });
			await refreshAll();
			if (r.presets) presetState = r.presets;
			else await refreshPresets();
			presetStatus = enabled
				? `Applied preset ${id} in one click: ${r.weights_touched} weights written; undo bytes=${r.undo_bytes}`
				: `Turned preset ${id} off; edited tensors now ${state?.edited?.length ?? 0}`;
		} catch (e: any) {
			presetStatus = `Preset switch failed: ${e.message}`;
		} finally {
			presetBusy = false;
		}
	}

	async function deletePreset(id: string) {
		presetBusy = true;
		try {
			presetState = await lwAction('preset_delete', { id });
			presetStatus = `Deleted preset ${id}`;
		} catch (e: any) {
			presetStatus = `Delete preset failed: ${e.message}`;
		} finally {
			presetBusy = false;
		}
	}

	async function measurePreset(id: string) {
		measureBusy = true;
		presetStatus = '';
		measureProgress = 'starting measurement';
		try {
			const rows = presetQuestions
				.split(/\r?\n/)
				.map((l) => l.trim())
				.filter(Boolean)
				.map((line) => {
					const [q, ...rest] = line.split('=>');
					const expected = rest.join('=>').trim();
					return { question: q.trim(), expected, original: '', preset: '', random: '', original_ok: false, preset_ok: false, random_ok: false };
				});
			if (rows.length === 0) throw new Error('write at least one question line');
			if (state?.edited?.length) {
				measureProgress = 'restoring edited weights for a clean baseline';
				await api('/live-weights/restore', { all: true });
				await refreshAll();
				await refreshPresets();
			}
			const correct = (answer: string, expected: string) => {
				if (!expected) return false;
				return answer.toLowerCase().includes(expected.toLowerCase());
			};
			const maxTok = Math.max(1, Number(presetMaxTokens));
			measureProgress = 'asking original weights';
			for (const row of rows) {
				const a = await askModel(row.question, maxTok, false);
				row.original = a.content || '(empty)';
				row.original_ok = correct(row.original, row.expected);
			}
			measureProgress = 'applying preset';
			const pa = await lwAction('preset_apply', { id, enabled: true });
			await refreshAll();
			await refreshPresets();
			for (const row of rows) {
				const a = await askModel(row.question, maxTok, false);
				row.preset = a.content || '(empty)';
				row.preset_ok = correct(row.preset, row.expected);
			}
			measureProgress = 'turning preset off';
			await lwAction('preset_apply', { id, enabled: false });
			await refreshAll();
			measureProgress = 'applying random baseline (same number of weights)';
			const ra = await lwAction('preset_random', { id, enabled: true });
			await refreshAll();
			for (const row of rows) {
				const a = await askModel(row.question, maxTok, false);
				row.random = a.content || '(empty)';
				row.random_ok = correct(row.random, row.expected);
			}
			measureProgress = 'turning random baseline off';
			await lwAction('preset_random', { id, enabled: false });
			await refreshAll();
			const measurement = {
				rows,
				questions: rows.map((r) => r.question),
				preset_weights: pa.weights_touched,
				random_weights: ra.weights_touched,
				random_seed: ra.random_seed,
				random_steps: ra.steps,
				preset_summary: { correct: rows.filter((r) => r.preset_ok).length, total: rows.length },
				random_summary: { correct: rows.filter((r) => r.random_ok).length, total: rows.length },
				original_summary: { correct: rows.filter((r) => r.original_ok).length, total: rows.length }
			};
			await lwAction('preset_note_measure', { id, measurement });
			await refreshPresets();
			presetStatus = `Measured preset ${id}: preset ${measurement.preset_summary.correct}/${rows.length} correct, random baseline ${measurement.random_summary.correct}/${rows.length} correct, both touched ${pa.weights_touched}/${ra.weights_touched} weights`;
			measureProgress = 'done';
		} catch (e: any) {
			presetStatus = `Measure failed: ${e.message}`;
			measureProgress = '';
			try {
				await lwAction('preset_random', { enabled: false });
				await lwAction('preset_apply', { enabled: false });
				await refreshAll();
				await refreshPresets();
			} catch {}
		} finally {
			measureBusy = false;
		}
	}

	async function refreshSteering() {
		try {
			steeringState = await lwAction('steering_state');
		} catch (e: any) {
			steerStatus = `Steering list failed: ${e.message}`;
		}
	}

	async function buildSteering() {
		steerBusy = true;
		steerStatus = '';
		steerBefore = '';
		steerAfter = '';
		steerCurrent = '';
		try {
			if (state?.edited?.length) throw new Error('edited weights are present; turn them all off before measuring hidden states');
			const name = steerName.trim();
			const inside = steerInside.trim();
			const outside = steerOutside.trim();
			const target = steerTarget.trim();
			if (!name || !inside || !outside || !target) throw new Error('name, inside, outside and target are required');
			const questions = steerExamples.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
			if (questions.length === 0) throw new Error('write at least one example question');
			const tok = await api('/tokenize', { content: target, add_special: false });
			const targetTokens: number[] = tok.tokens ?? [];
			if (targetTokens.length !== 1) throw new Error(`target "${target}" tokenized to ${targetTokens.length} tokens; use a single-token word`);
			const examples: any[] = [];
			for (let i = 0; i < questions.length; i++) {
				const q = questions[i];
				const pin = `${q} ${inside}`.trim();
				const pout = `${q} ${outside}`.trim();
				const tmpl = (content: string) =>
					api('/apply-template', {
						messages: [{ role: 'user', content }],
						reasoning_effort: 'none',
						chat_template_kwargs: { enable_thinking: false }
					});
				const fmtIn = await tmpl(pin);
				const fmtOut = await tmpl(pout);
				steerProgress = `reading hidden state ${i * 2 + 1} of ${questions.length * 2}: ${pin.slice(0, 60)}`;
				const hin = await api('/live-weights/hidden', { prompt: fmtIn.prompt });
				steerProgress = `reading hidden state ${i * 2 + 2} of ${questions.length * 2}: ${pout.slice(0, 60)}`;
				const hout = await api('/live-weights/hidden', { prompt: fmtOut.prompt });
				if (!Array.isArray(hin.hidden) || !Array.isArray(hout.hidden)) throw new Error('hidden-state response missing hidden vector');
				examples.push({
					question: q,
					prompt_inside: pin,
					prompt_outside: pout,
					n_tokens_inside: hin.n_tokens,
					n_tokens_outside: hout.n_tokens,
					hidden_inside: hin.hidden,
					hidden_outside: hout.hidden
				});
			}
			steerProgress = 'solving direction from inside/outside hidden states';
			const r = await lwAction('steering_build', {
				name,
				inside,
				outside,
				target,
				target_token: targetTokens[0],
				examples
			});
			steeringState = r.steering;
			const m = r.direction.measures;
			steerStatus = `Built direction ${r.direction.id} "${r.direction.name}": target token ${r.direction.target_token} (${target}), dim ${m.dim}, pairs ${m.pairs}, a.h_in min/mean ${fmtNum(m.inside_min)}/${fmtNum(m.inside_mean)}, |a.h_out| max ${fmtNum(m.outside_max_abs)}, beta ${fmtNum(r.direction.beta)}`;
			steerProgress = 'direction saved';
		} catch (e: any) {
			steerStatus = `Build direction failed: ${e.message}`;
			steerProgress = '';
		} finally {
			steerBusy = false;
		}
	}

	async function toggleSteering(id: string, enabled: boolean) {
		steerBusy = true;
		try {
			const r = await lwAction('steering_toggle', { id, enabled });
			await refreshAll();
			if (r.steering) steeringState = r.steering;
			else await refreshSteering();
			steerStatus = `Direction ${id} switched ${enabled ? 'ON' : 'OFF'}: ${r.rows_written} output row(s) written, ${r.bytes_written} bytes; active=${(r.active ?? []).join(', ') || 'none'}; undo bytes=${r.undo_bytes}`;
		} catch (e: any) {
			steerStatus = `Steering switch failed: ${e.message}`;
		} finally {
			steerBusy = false;
		}
	}

	async function testSteering(id: string) {
		steerBusy = true;
		steerStatus = '';
		try {
			const prompt = steerTestPrompt.trim();
			if (!prompt) throw new Error('test prompt is required');
			const dir = (steeringState?.directions ?? []).find((d: any) => d.id === id);
			if (!dir) throw new Error('unknown direction');
			if (dir.enabled) {
				await toggleSteering(id, false);
			}
			steerProgress = 'asking before (direction off)';
			const before = await askModel(prompt, 12, false);
			steerBefore = before.content || '(empty)';
			steerProgress = 'switching direction on and asking after';
			await toggleSteering(id, true);
			const after = await askModel(prompt, 12, false);
			steerAfter = after.content || '(empty)';
			steerCurrent = steerAfter;
			await lwAction('steering_note', { id, test: { prompt, before: steerBefore, after: steerAfter } });
			await refreshSteering();
			steerStatus = `Before/after on "${prompt}": before=${JSON.stringify(steerBefore)}, after=${JSON.stringify(steerAfter)} (switch left ON)`;
			steerProgress = 'test done'; 
		} catch (e: any) {
			steerStatus = `Steering test failed: ${e.message}`;
			steerProgress = '';
		} finally {
			steerBusy = false;
		}
	}

	async function askSteeringCurrent() {
		steerBusy = true;
		try {
			steerProgress = 'asking with the current switch state';
			const r = await askModel(steerTestPrompt.trim(), 12, false);
			steerCurrent = r.content || '(empty)';
			const active = (steeringState?.active ?? []).join(', ') || 'none';
			steerStatus = `Current answer with steering switches [${active}]: ${JSON.stringify(steerCurrent)}`;
			steerProgress = '';
		} catch (e: any) {
			steerStatus = `Ask failed: ${e.message}`;
		} finally {
			steerBusy = false;
		}
	}

	async function deleteSteering(id: string) {
		steerBusy = true;
		try {
			steeringState = await lwAction('steering_delete', { id });
			steerStatus = `Deleted direction ${id}`;
		} catch (e: any) {
			steerStatus = `Delete direction failed: ${e.message}`;
		} finally {
			steerBusy = false;
		}
	}

	function selectTab(t: 'editor' | 'answer' | 'experts' | 'presets' | 'steering') {
		tab = t;
		if (t === 'experts') void refreshExperts();
		if (t === 'presets') void refreshPresets();
		if (t === 'steering') void refreshSteering();
	}

	function fmtBytes(n: number) {
		if (n >= 1024 * 1024 * 1024) return `${(n / 1024 / 1024 / 1024).toFixed(2)} GiB`;
		if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(2)} MiB`;
		if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
		return `${n} B`;
	}

	function fmtNum(v: number) {
		if (!Number.isFinite(v)) return String(v);
		return Number(v.toPrecision(7)).toString();
	}

	onMount(() => {
		void refreshAll(true);
	});
</script>

<svelte:head>
	<title>Live Weights - GrayLLAMA</title>
</svelte:head>

<div class="lw-root">
	<div class="lw-head">
		<div>
			<h1>Live Weights</h1>
			<p class="lw-sub">
				Edit the running model's weights in its live GPU memory. No reload, no shadow copy, the GGUF on disk is
				never written.
			</p>
		</div>
		<div class="lw-tabs">
			<button class:active={tab === 'editor'} onclick={() => selectTab('editor')}>Weight editor</button>
			<button class:active={tab === 'answer'} onclick={() => selectTab('answer')}>Targeted answer edit</button>
			<button class:active={tab === 'experts'} onclick={() => selectTab('experts')}>Expert pruning</button>
			<button class:active={tab === 'presets'} onclick={() => selectTab('presets')}>Edit presets</button>
			<button class:active={tab === 'steering'} onclick={() => selectTab('steering')}>Steering directions</button>
			<button disabled={loading} onclick={() => refreshAll()}>{loading ? 'Refreshing...' : 'Refresh'}</button>
		</div>
	</div>

	{#if state}
		<div class="lw-state">
			<span><b>Model:</b> {state.model}</span>
			<span><b>Backends:</b> {(state.backends ?? []).join(', ')}</span>
			<span><b>Tensors:</b> {state.tensor_count} ({state.editable_tensor_count} editable)</span>
			<span><b>GPU-mapped:</b> {state.dev_dri_tensor_count}/{state.tensor_count} tensors, {fmtBytes(state.dev_dri_tensor_bytes)}</span>
			<span><b>Edited:</b> {editedList.length ? editedList.join(', ') : 'none'}</span>
			<span><b>Undo:</b> {(state.undo_history ?? []).length} op(s), {fmtBytes(state.undo_bytes)}</span>
		</div>
	{/if}

	{#if tab === 'editor'}
		<div class="lw-grid">
			<div class="lw-panel lw-list-panel">
				<div class="lw-panel-head">
					<h2>Running model tensors</h2>
					<input class="lw-filter" placeholder="Filter by name or type..." bind:value={filter} />
				</div>
				<div class="lw-count">{filteredTensors.length} matching tensors{filteredTensors.length > 400 ? ' (showing first 400)' : ''}</div>
				<div class="lw-list">
					{#if shownTensors.length === 0}
						<p class="lw-muted">No tensors. Check the server is the new build and the model is loaded.</p>
					{/if}
					{#each shownTensors as t (t.name)}
						<button class="lw-row" class:selected={selected === t.name} onclick={() => pickTensor(t.name)}>
							<span class="lw-name">{t.name}</span>
							<span class="lw-badges">
								<span class="badge">{t.type}</span>
								{#if t.edited}<span class="badge edited">edited</span>{/if}
								{#if t.editable}<span class="badge ok">editable</span>{/if}
								{#if t.dev_dri_mapped}<span class="badge gpu">GPU</span>{/if}
							</span>
							<span class="lw-dims">{t.dims.join(' x ')} &middot; {fmtBytes(t.bytes)}</span>
						</button>
					{/each}
				</div>
			</div>

			<div class="lw-panel">
				<h2>Selected tensor</h2>
				{#if selectedInfo}
					<div class="lw-meta">
						<div><b>Name:</b> <code>{selectedInfo.name}</code></div>
						<div><b>Type:</b> {selectedInfo.type} &nbsp; <b>Dims:</b> {selectedInfo.dims.join(' x ')}</div>
						<div><b>Elements:</b> {selectedInfo.n_elements} &nbsp; <b>Bytes:</b> {selectedInfo.bytes} ({fmtBytes(selectedInfo.bytes)})</div>
						<div><b>Backend:</b> {selectedInfo.backend} &nbsp; <b>GPU:</b> {selectedInfo.gpu ? 'yes' : 'no'} &nbsp; <b>Mapped:</b> {selectedInfo.mapped ? 'yes' : 'no'} &nbsp; <b>/dev/dri:</b> {selectedInfo.dev_dri_mapped ? 'yes' : 'no'}</div>
						<div><b>Live address:</b> <code>{selectedInfo.address || '-'}</code> &nbsp; <b>Editable:</b> {selectedInfo.editable ? 'yes' : 'no'} &nbsp; <b>Edited:</b> {selectedInfo.edited ? 'yes' : 'no'}</div>
					</div>

					<div class="lw-form-row">
						<label>Scope
							<select bind:value={scope}>
								<option value="tensor">tensor</option>
								<option value="row">row (dim 1)</option>
								<option value="block">block (dim 2)</option>
							</select>
						</label>
						<label>Row
							<input type="number" min="0" bind:value={row} />
						</label>
						<label>Block
							<input type="number" min="0" bind:value={block} />
						</label>
						<label>Read count
							<input type="number" min="1" max="4096" bind:value={readCount} />
						</label>
						<button onclick={readValues} disabled={busy || !selectedInfo.editable}>Read live values</button>
					</div>

					{#if readResult}
						<div class="lw-read">
							<div class="lw-read-head">
								<b>Live values ({readResult.tensor} / {readResult.scope} / {readResult.type})</b>
								<span>{readResult.n} values, min {fmtNum(readResult.stats.min)}, max {fmtNum(readResult.stats.max)}, mean {fmtNum(readResult.stats.mean)}, norm {fmtNum(readResult.stats.norm)}</span>
							</div>
							<div class="lw-values">
								{#each readResult.values as v, i}
									<span class="lw-val"><i>{i}</i>{fmtNum(v)}</span>
								{/each}
							</div>
						</div>
					{/if}

					<h3>Change weights</h3>
					<div class="lw-form-row">
						<label>Operation
							<select bind:value={op}>
								<option value="scale">multiply (scale)</option>
								<option value="add">add</option>
								<option value="set">set value</option>
								<option value="zero">zero</option>
								<option value="noise">add noise</option>
							</select>
						</label>
						<label>Value
							<input type="number" step="any" bind:value={value} />
						</label>
						{#if op === 'noise'}
							<label>Seed (optional)
								<input type="number" bind:value={seed} />
							</label>
						{/if}
						<button class="primary" onclick={applyOperation} disabled={busy || !selectedInfo.editable}>Apply to live GPU memory</button>
					</div>
					<div class="lw-form-row">
						<button onclick={undoLast} disabled={busy || !state?.can_undo}>Undo last operation</button>
						<button onclick={restoreSelected} disabled={busy || !selectedInfo.editable}>Restore tensor from GGUF</button>
						<button onclick={restoreAllEdited} disabled={busy || editedList.length === 0}>Restore all edited</button>
					</div>
					<p class="lw-hint">
						Quantized tensors are written back in their own quant format ({selectedInfo.type}) in the tensor's
						live Vulkan device mapping. A read after apply shows the changed numbers; Undo copies the old
						bytes back.
					</p>
				{:else}
					<p class="lw-muted">Select a tensor on the left.</p>
				{/if}
				{#if status}<div class="lw-status">{status}</div>{/if}
			</div>
		</div>
	{:else if tab === 'answer'}
		<div class="lw-panel lw-answer-panel">
			<h2>Targeted answer edit</h2>
			<p class="lw-hint">
				This edits rows of <code>output.weight</code> in live GPU memory until the model answers the question
				with the new word instead of the old one, then proves it by asking the running model again. Undo restores
				the original row bytes and asks again.
			</p>
			<div class="lw-form-row">
				<label class="wide">Question
					<textarea rows="2" bind:value={question}></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<label>New answer (word)
					<input type="text" bind:value={newAnswer} />
				</label>
				<button class="primary" onclick={runTargetedEdit} disabled={answerBusy}>Apply targeted answer edit</button>
				<button onclick={askNow} disabled={answerBusy}>Ask model now</button>
				<button onclick={undoTargetedEdit} disabled={answerBusy || (answerUndoCount === 0 && !state?.can_undo)}>Undo edit</button>
			</div>

			<div class="lw-answer-cards">
				<div class="lw-card">
					<span>Baseline answer</span>
					<strong>{baselineAnswer || '-'}</strong>
				</div>
				<div class="lw-card">
					<span>Current answer (live weights)</span>
					<strong>{currentAnswer || '-'}</strong>
				</div>
				<div class="lw-card">
					<span>Tracked targeted ops</span>
					<strong>{answerUndoCount}</strong>
				</div>
			</div>
			{#if answerStatus}<div class="lw-status">{answerStatus}</div>{/if}
			<div class="lw-log">
				{#each answerLog as line}
					<div>{line}</div>
				{/each}
			</div>
		</div>
	{:else if tab === 'experts'}
		<div class="lw-panel lw-answer-panel">
			<h2>Expert pruning (MoE)</h2>
			{#if expertState && !expertState.is_moe}
				<div class="lw-status" data-testid="not-moe">{expertState.message}</div>
			{:else if expertState && expertState.is_moe}
				<p class="lw-hint">
					Switch whole experts off and back on in the live GPU weights, per layer. Each expert is the
					<code>block</code> (third dimension index) of <code>ffn_gate_exps</code>, <code>ffn_up_exps</code> and
					<code>ffn_down_exps</code>; rows are rewritten in the tensor's own quant format. Every cut is one undo
					operation, so the existing Undo button restores the exact original bytes.
				</p>
				<div class="lw-state">
					<span><b>MoE model:</b> yes</span>
					<span><b>Layers with experts:</b> {expertState.layer_count}</span>
					<span><b>Experts per layer:</b> {expertState.expert_count}</span>
					<span><b>Experts off:</b> {expertState.off_count}</span>
				</div>
				<div class="lw-form-row">
					<label>Layer
						<select bind:value={expertLayer}>
							{#each expertState.layers as l (l.layer)}
								<option value={l.layer}>{l.layer}</option>
							{/each}
						</select>
					</label>
					<button onclick={loadExpertLayer} disabled={expertBusy}>Show experts for layer</button>
					<button onclick={refreshExperts} disabled={expertBusy}>Refresh expert state</button>
					<button onclick={undoExpertCut} disabled={expertBusy || !state?.can_undo}>Undo last cut (existing undo path)</button>
				</div>
				{#if expertLayerData && expertLayerData.selected_layer !== undefined}
					<p class="lw-hint">
						Layer {expertLayerData.selected_layer}: showing all {expertLayerData.experts?.length ?? 0} experts. Row and byte
						ranges are in the live tensor layout (0-based, end exclusive for bytes; rows show inclusive range).
					</p>
					<div class="lw-expert-list">
						{#each expertLayerData.experts as ex (ex.expert)}
							<div class="lw-expert-card" data-expert={ex.expert}>
								<div class="lw-expert-head">
									<b>Expert {ex.expert}</b>
									<span class="badge" class:ok={ex.enabled} class:edited={!ex.enabled}>{ex.enabled ? 'ON' : 'OFF'}</span>
									<button onclick={() => setExpert(ex.expert, !ex.enabled)} disabled={expertBusy}>
										{ex.enabled ? 'Switch off' : 'Switch on'}
									</button>
								</div>
								{#each ex.parts as p}
									<div class="lw-expert-part">
										<b>{p.kind}</b> <code>{p.tensor}</code> ({p.type}, {p.dims.join(' x ')}) &middot;
										block {p.block}, rows {p.row_start}..{p.row_start + p.n_rows - 1} ({p.n_rows} rows),
										bytes {p.byte_start}..{p.byte_start + p.byte_count - 1} ({fmtBytes(p.byte_count)}),
										{p.n_elements} weights, {p.row_bytes} bytes/row
									</div>
								{/each}
							</div>
						{/each}
					</div>
				{:else}
					<p class="lw-muted">Loading expert ranges...</p>
				{/if}
			{:else}
				<p class="lw-muted">Loading expert layout...</p>
			{/if}
			{#if expertStatus}<div class="lw-status">{expertStatus}</div>{/if}
		</div>
	{:else if tab === 'presets'}
		<div class="lw-panel lw-answer-panel">
			<h2>Edit presets</h2>
			<p class="lw-hint">
				Save a named edit (one or more weight operations), apply it in one click, and measure it against a random
				edit that touches the same number of weights. Measurement runs the same questions on original weights, the
				preset, and the random baseline, then shows all three side by side.
			</p>
			<h3>Build a preset</h3>
			<div class="lw-form-row">
				<label>Name
					<input type="text" bind:value={presetName} placeholder="Preset name" />
				</label>
				<label>Tensor
					<input type="text" bind:value={presetTensor} placeholder="output.weight" />
				</label>
				<label>Scope
					<select bind:value={presetScope}>
						<option value="tensor">tensor</option>
						<option value="row">row (dim 1)</option>
						<option value="block">block (dim 2)</option>
					</select>
				</label>
				<label>Row
					<input type="number" min="0" bind:value={presetRow} />
				</label>
				<label>Block
					<input type="number" min="0" bind:value={presetBlock} />
				</label>
				<label>Operation
					<select bind:value={presetOp}>
						<option value="scale">multiply (scale)</option>
						<option value="add">add</option>
						<option value="set">set value</option>
						<option value="zero">zero</option>
						<option value="noise">add noise</option>
					</select>
				</label>
				<label>Value
					<input type="number" step="any" bind:value={presetValue} />
				</label>
				<button onclick={addPresetStep}>Add step</button>
				<button class="primary" onclick={savePreset} disabled={presetBusy}>Save preset</button>
				<button onclick={() => (presetSteps = [])} disabled={presetSteps.length === 0}>Clear steps</button>
			</div>
			{#if presetSteps.length > 0}
				<div class="lw-step-list">
					{#each presetSteps as s, i}
						<div class="lw-expert-part">
							step {i + 1}: {s.op} value {s.value} on <code>{s.tensor}</code> ({s.scope}
							{#if s.scope === 'row'}, row {s.row}{/if}
							{#if s.scope === 'row' || s.scope === 'block'}, block {s.block}{/if})
						</div>
					{/each}
				</div>
			{/if}
			<h3>Saved presets</h3>
			{#if presetState}
				{#if (presetState.presets ?? []).length === 0}
					<p class="lw-muted">No presets saved yet.</p>
				{/if}
				{#each presetState.presets as p (p.id)}
					<div class="lw-preset-card" data-preset={p.id}>
						<div class="lw-expert-head">
							<b>{p.name}</b>
							<span class="badge">{p.id}</span>
							<span class="badge" class:ok={p.active} class:edited={!p.active && p.active === false && p.measurement}>{p.active ? 'APPLIED' : 'OFF'}</span>
							<span class="lw-dims">{p.steps.length} step(s), {p.weights_touched} weights, {fmtBytes(p.bytes_touched)}</span>
							<button class="primary" onclick={() => togglePreset(p.id, !p.active)} disabled={presetBusy || measureBusy}>
								{p.active ? 'Turn off' : 'Apply in one click'}
							</button>
							<button onclick={() => measurePreset(p.id)} disabled={presetBusy || measureBusy}>Measure preset vs random</button>
							<button onclick={() => deletePreset(p.id)} disabled={presetBusy || measureBusy || p.active}>Delete</button>
						</div>
						<div class="lw-expert-part">
							{#each p.steps as s, i}
								<span>{i > 0 ? ' + ' : ''}{s.op} {s.value} <code>{s.tensor}</code> ({s.scope}{s.scope === 'row' ? ` row ${s.row}` : ''}{s.scope === 'block' ? ` block ${s.block}` : ''})</span>
							{/each}
						</div>
						{#if p.measurement && p.measurement.rows}
							<div class="lw-read" data-measure={p.id}>
								<div class="lw-read-head">
									<b>Measured side by side</b>
									<span>
										weights touched: preset {p.measurement.preset_weights}, random baseline {p.measurement.random_weights}
										(random seed {p.measurement.random_seed}) &middot;
										correct: preset {p.measurement.preset_summary?.correct}/{p.measurement.preset_summary?.total}, random {p.measurement.random_summary?.correct}/{p.measurement.random_summary?.total}, original {p.measurement.original_summary?.correct}/{p.measurement.original_summary?.total}
									</span>
								</div>
								<table class="lw-table">
									<thead>
										<tr><th>Question</th><th>Original</th><th>Preset</th><th>Random baseline (same weights)</th></tr>
									</thead>
									<tbody>
										{#each p.measurement.rows as row}
											<tr>
												<td>{row.question}<br /><small>expected: {row.expected || '-'}</small></td>
												<td class:ok-cell={row.original_ok}>{row.original}</td>
												<td class:ok-cell={row.preset_ok}>{row.preset}</td>
												<td class:ok-cell={row.random_ok}>{row.random}</td>
											</tr>
										{/each}
									</tbody>
								</table>
							</div>
						{/if}
					</div>
				{/each}
			{:else}
				<p class="lw-muted">Loading presets...</p>
			{/if}
			<h3>Measurement questions</h3>
			<div class="lw-form-row">
				<label class="wide">One question per line; optional expected answer after =&gt;
					<textarea rows="4" bind:value={presetQuestions}></textarea>
				</label>
				<label>Max tokens
					<input type="number" min="1" max="128" bind:value={presetMaxTokens} />
				</label>
			</div>
			{#if measureProgress}<div class="lw-status">Measurement: {measureProgress}</div>{/if}
			{#if presetStatus}<div class="lw-status">{presetStatus}</div>{/if}
		</div>
	{:else}
		<div class="lw-panel lw-answer-panel">
			<h2>Steering directions</h2>
			<p class="lw-hint">
				Build a direction from example pairs using the running model's real final hidden states (one inside
				instruction and one outside instruction per question). The page saves the direction, and the switch adds
				its vector to the target token row of <code>output.weight</code> live in GPU memory. The before/after test asks
				the same prompt with the switch off and then on.
			</p>
			<h3>Build a direction</h3>
			<div class="lw-form-row">
				<label>Name
					<input type="text" bind:value={steerName} />
				</label>
				<label>Inside instruction
					<input type="text" bind:value={steerInside} size="34" />
				</label>
				<label>Outside instruction
					<input type="text" bind:value={steerOutside} size="30" />
				</label>
				<label>Target word (1 token)
					<input type="text" bind:value={steerTarget} />
				</label>
			</div>
			<div class="lw-form-row">
				<label class="wide">Example questions, one per line
					<textarea rows="4" bind:value={steerExamples}></textarea>
				</label>
				<button class="primary" onclick={buildSteering} disabled={steerBusy}>Build from examples</button>
			</div>
			{#if steerProgress}<div class="lw-status">{steerProgress}</div>{/if}
			<h3>Saved directions</h3>
			{#if steeringState}
				{#if (steeringState.directions ?? []).length === 0}
					<p class="lw-muted">No steering directions saved yet.</p>
				{/if}
				{#each steeringState.directions as d (d.id)}
					<div class="lw-steer-card" data-steer={d.id}>
						<div class="lw-expert-head">
							<b>{d.name}</b>
							<span class="badge">{d.id}</span>
							<span class="badge" class:ok={d.enabled} class:edited={!d.enabled}>{d.enabled ? 'ON' : 'OFF'}</span>
							<span class="lw-dims">target {d.target} (token {d.target_token}), beta {fmtNum(d.beta)}</span>
							<button class="primary" onclick={() => toggleSteering(d.id, !d.enabled)} disabled={steerBusy}>
								{d.enabled ? 'Switch off' : 'Switch on'}
							</button>
							<button onclick={() => testSteering(d.id)} disabled={steerBusy}>Test before / after</button>
							<button onclick={() => deleteSteering(d.id)} disabled={steerBusy || d.enabled}>Delete</button>
						</div>
						<div class="lw-expert-part">
							Inside: <code>{d.inside}</code> &middot; Outside: <code>{d.outside}</code><br />
							Measured on {d.measures?.pairs} pair(s), dim {d.measures?.dim}: a.h_inside min {fmtNum(d.measures?.inside_min)}, mean
							{fmtNum(d.measures?.inside_mean)}; |a.h_outside| max {fmtNum(d.measures?.outside_max_abs)}
						</div>
						{#if d.test && (d.test.before || d.test.after)}
							<div class="lw-answer-cards">
								<div class="lw-card">
									<span>Before (switch off)</span>
									<strong>{d.test.before || '-'}</strong>
								</div>
								<div class="lw-card">
									<span>After (switch on)</span>
									<strong>{d.test.after || '-'}</strong>
								</div>
							</div>
							<div class="lw-dims">Test prompt: {d.test.prompt}</div>
						{/if}
					</div>
				{/each}
			{:else}
				<p class="lw-muted">Loading steering directions...</p>
			{/if}
			<h3>Test prompt and answers</h3>
			<div class="lw-form-row">
				<label class="wide">Prompt
					<textarea rows="2" bind:value={steerTestPrompt}></textarea>
				</label>
				<button onclick={askSteeringCurrent} disabled={steerBusy}>Ask now with current switch</button>
			</div>
			<div class="lw-answer-cards">
				<div class="lw-card">
					<span>Before (switch off)</span>
					<strong>{steerBefore || '-'}</strong>
				</div>
				<div class="lw-card">
					<span>After (switch on)</span>
					<strong>{steerAfter || '-'}</strong>
				</div>
				<div class="lw-card">
					<span>Current answer (switch as it is now)</span>
					<strong>{steerCurrent || '-'}</strong>
				</div>
			</div>
			{#if steerStatus}<div class="lw-status">{steerStatus}</div>{/if}
		</div>
	{/if}
</div>

<style>
	.lw-root {
		height: 100vh;
		overflow-y: auto;
		padding: 2.5rem 1.5rem 3rem 1.5rem;
		box-sizing: border-box;
		color: #111827;
		background: #f8fafc;
		font-family: ui-sans-serif, system-ui, sans-serif;
	}
	.lw-head {
		display: flex;
		justify-content: space-between;
		align-items: flex-start;
		gap: 1rem;
		flex-wrap: wrap;
		max-width: 1500px;
		margin: 0 auto 1rem auto;
	}
	.lw-head h1 {
		font-size: 1.8rem;
		font-weight: 700;
		margin: 0;
	}
	.lw-sub {
		margin: 0.35rem 0 0 0;
		color: #4b5563;
		font-size: 0.9rem;
		max-width: 60rem;
	}
	.lw-tabs {
		display: flex;
		gap: 0.5rem;
		flex-wrap: wrap;
	}
	.lw-tabs button.active {
		background: #1d4ed8;
		color: #fff;
		border-color: #1d4ed8;
	}
	button {
		font: inherit;
		font-size: 0.82rem;
		padding: 0.4rem 0.7rem;
		border-radius: 0.4rem;
		border: 1px solid #cbd5e1;
		background: #fff;
		color: #111827;
		cursor: pointer;
	}
	button:hover:not(:disabled) {
		border-color: #64748b;
	}
	button:disabled {
		opacity: 0.45;
		cursor: not-allowed;
	}
	button.primary {
		background: #1d4ed8;
		border-color: #1d4ed8;
		color: #fff;
		font-weight: 600;
	}
	.lw-state {
		max-width: 1500px;
		margin: 0 auto 1rem auto;
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem 1.2rem;
		padding: 0.65rem 0.85rem;
		border: 1px solid #dbe3ee;
		border-radius: 0.6rem;
		background: #fff;
		font-size: 0.82rem;
	}
	.lw-grid {
		max-width: 1500px;
		margin: 0 auto;
		display: grid;
		grid-template-columns: minmax(320px, 460px) minmax(0, 1fr);
		gap: 1rem;
		align-items: start;
	}
	@media (max-width: 1000px) {
		.lw-grid {
			grid-template-columns: 1fr;
		}
	}
	.lw-panel {
		background: #fff;
		border: 1px solid #dbe3ee;
		border-radius: 0.75rem;
		padding: 1rem;
		box-sizing: border-box;
	}
	.lw-answer-panel {
		max-width: 1500px;
		margin: 0 auto;
	}
	.lw-panel h2 {
		margin: 0 0 0.6rem 0;
		font-size: 1.05rem;
	}
	.lw-panel h3 {
		margin: 1.1rem 0 0.5rem 0;
		font-size: 0.95rem;
	}
	.lw-list-panel {
		display: flex;
		flex-direction: column;
		max-height: calc(100vh - 220px);
		min-height: 360px;
	}
	.lw-panel-head {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 0.6rem;
	}
	.lw-panel-head h2 {
		margin: 0;
	}
	.lw-filter {
		font: inherit;
		font-size: 0.8rem;
		padding: 0.35rem 0.5rem;
		border: 1px solid #cbd5e1;
		border-radius: 0.4rem;
		width: 12rem;
	}
	.lw-count {
		color: #64748b;
		font-size: 0.75rem;
		margin: 0.4rem 0;
	}
	.lw-list {
		overflow-y: auto;
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		flex: 1;
	}
	.lw-row {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 0.15rem;
		width: 100%;
		text-align: left;
		border: 0;
		border-bottom: 1px solid #f1f5f9;
		border-radius: 0;
		padding: 0.42rem 0.55rem;
		background: #fff;
	}
	.lw-row:hover {
		background: #f1f5f9;
	}
	.lw-row.selected {
		background: #dbeafe;
	}
	.lw-name {
		font-family: ui-monospace, monospace;
		font-size: 0.76rem;
		word-break: break-all;
	}
	.lw-badges {
		display: flex;
		gap: 0.25rem;
		flex-wrap: wrap;
	}
	.badge {
		font-size: 0.64rem;
		padding: 0.05rem 0.3rem;
		border-radius: 0.25rem;
		background: #e2e8f0;
		color: #334155;
	}
	.badge.ok {
		background: #dcfce7;
		color: #166534;
	}
	.badge.gpu {
		background: #ede9fe;
		color: #5b21b6;
	}
	.badge.edited {
		background: #fee2e2;
		color: #991b1b;
	}
	.lw-dims {
		color: #64748b;
		font-size: 0.68rem;
	}
	.lw-meta {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		font-size: 0.8rem;
		padding: 0.6rem;
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		word-break: break-word;
	}
	.lw-form-row {
		display: flex;
		flex-wrap: wrap;
		align-items: flex-end;
		gap: 0.55rem;
		margin: 0.65rem 0;
	}
	.lw-form-row label {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		font-size: 0.72rem;
		color: #475569;
	}
	.lw-form-row label.wide {
		flex: 1;
		min-width: 320px;
	}
	input,
	select,
	textarea {
		font: inherit;
		font-size: 0.8rem;
		padding: 0.35rem 0.45rem;
		border: 1px solid #cbd5e1;
		border-radius: 0.4rem;
		background: #fff;
		color: #111827;
		box-sizing: border-box;
	}
	.lw-form-row input[type='number'] {
		width: 6.5rem;
	}
	textarea {
		width: 100%;
		resize: vertical;
	}
	.lw-hint {
		font-size: 0.76rem;
		color: #64748b;
		margin: 0.5rem 0 0 0;
		line-height: 1.35;
	}
	.lw-status {
		margin-top: 0.65rem;
		padding: 0.5rem 0.65rem;
		border-radius: 0.45rem;
		background: #eff6ff;
		border: 1px solid #bfdbfe;
		color: #1e3a8a;
		font-size: 0.78rem;
		word-break: break-word;
	}
	.lw-read {
		margin-top: 0.6rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		padding: 0.55rem;
		background: #f8fafc;
	}
	.lw-read-head {
		display: flex;
		flex-direction: column;
		gap: 0.15rem;
		font-size: 0.74rem;
		color: #475569;
		margin-bottom: 0.4rem;
	}
	.lw-values {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem;
		max-height: 12rem;
		overflow-y: auto;
	}
	.lw-val {
		font-family: ui-monospace, monospace;
		font-size: 0.7rem;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.25rem;
		padding: 0.1rem 0.3rem;
		white-space: nowrap;
	}
	.lw-val i {
		font-style: normal;
		color: #94a3b8;
		margin-right: 0.25rem;
	}
	.lw-answer-cards {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
		gap: 0.6rem;
		margin: 0.75rem 0;
	}
	.lw-card {
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		padding: 0.6rem 0.7rem;
		background: #f8fafc;
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		font-size: 0.74rem;
		color: #475569;
	}
	.lw-card strong {
		font-family: ui-monospace, monospace;
		font-size: 1rem;
		color: #111827;
		white-space: pre-wrap;
		word-break: break-word;
	}
	.lw-log {
		margin-top: 0.75rem;
		padding: 0.6rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		background: #0f172a;
		color: #e2e8f0;
		font-family: ui-monospace, monospace;
		font-size: 0.72rem;
		line-height: 1.45;
		max-height: 22rem;
		overflow-y: auto;
		white-space: pre-wrap;
		word-break: break-word;
	}
	.lw-muted {
		color: #64748b;
		font-size: 0.8rem;
	}
	.lw-expert-list {
		max-height: 48rem;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		margin-top: 0.5rem;
	}
	.lw-expert-card,
	.lw-preset-card,
	.lw-steer-card {
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		padding: 0.5rem 0.6rem;
		background: #f8fafc;
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		margin-bottom: 0.5rem;
	}
	.lw-expert-head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.45rem;
		font-size: 0.8rem;
	}
	.lw-expert-part {
		font-size: 0.72rem;
		color: #475569;
		line-height: 1.4;
		word-break: break-word;
	}
	.lw-expert-part code {
		font-size: 0.7rem;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.25rem;
		padding: 0.02rem 0.2rem;
	}
	.lw-step-list {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		margin: 0.4rem 0;
	}
	.lw-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.74rem;
		margin-top: 0.4rem;
	}
	.lw-table th,
	.lw-table td {
		border: 1px solid #e2e8f0;
		padding: 0.35rem 0.45rem;
		text-align: left;
		vertical-align: top;
		white-space: pre-wrap;
		word-break: break-word;
	}
	.lw-table th {
		background: #f1f5f9;
		color: #334155;
	}
	.lw-table td.ok-cell {
		background: #dcfce7;
		color: #166534;
	}
</style>
