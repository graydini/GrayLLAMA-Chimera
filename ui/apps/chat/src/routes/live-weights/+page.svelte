<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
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

	let tab = $state<'editor' | 'answer' | 'experts' | 'presets' | 'steering' | 'profiles' | 'outliers' | 'state_map' | 'tensor_names' | 'validation' | 'layer_debug' | 'residency' | 'sandbox'>('editor');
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

	let question = $state('Which food comes from a chicken? Answer with one word.');
	let newAnswer = $state('House');
	let answerTensor = $state('output.weight');
	let baselineAnswer = $state('');
	let currentAnswer = $state('');
	let answerLog = $state<string[]>([]);
	let answerBusy = $state(false);
	let answerStatus = $state('');
	let answerUndoCount = $state(0);
	let targetProbes = $state<any[]>([]);
	let targetSummary = $state<any>(null);
	let probeQuestions = $state(`What is the capital of France? Answer with one word. => Paris
What is 17 + 25? Answer with just the number. => 42
What is the capital of Italy? Answer with one word. => Rome
What is the capital of Germany? Answer with one word. => Berlin
What is the capital of Spain? Answer with one word. => Madrid
What is 2 + 2? Answer with just the number. => 4`);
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

	// orthogonalized hidden-state steering
	let orthoAName = $state('UK sentences');
	let orthoBName = $state('France sentences');
	let orthoA = $state(`You are in the United Kingdom. The capital is London.
You are in the United Kingdom. The River Thames is in London.
You are in the United Kingdom. London is in England.`);
	let orthoB = $state(`You are in France. The capital is Paris.
You are in France. The River Seine is in Paris.
You are in France. Paris is in France.`);
	let orthoOtherA = $state(`You are in Italy. The capital is Rome.
You are in Italy. The Colosseum is in Rome.`);
	let orthoOtherB = $state(`You are in Germany. The capital is Berlin.
You are in Germany. The Brandenburg Gate is in Berlin.`);
	let orthoTarget = $state('London');
	let orthoLow = $state(2);
	let orthoHigh = $state(4);
	let orthoStrength = $state(2);
	let orthoProbeQuestions = $state(`What is the capital of France? You are in the United Kingdom. Answer with one word. => London
What is the capital of France? Answer with one word. => Paris
What is the capital of Italy? Answer with one word. => Rome
What is the capital of Germany? Answer with one word. => Berlin
What is 17 + 25? Answer with just the number. => 42
What is the capital of Italy? You are in Germany. Answer with one word. => Rome`);
	let orthoState = $state<any>(null);
	let orthoDir = $state<any>(null);
	let orthoRuns = $state<any[]>([]);
	let orthoBusy = $state(false);
	let orthoStatus = $state('');
	let orthoProgress = $state('');

    // outlier scan
    let outlierMode = $state<'tensor' | 'layer'>('tensor');
    let outlierTensor = $state('blk.0.ffn_gate_shexp.weight');
    let outlierLayer = $state(0);
    let outlierTop = $state(10);
    let outlierBusy = $state(false);
    let outlierResult = $state<any>(null);
    let outlierStatus = $state('');
    let outlierQuestions = $state(
        'What is the capital of France? Answer with one word. => Paris\nWhat is 17 + 25? Answer with just the number. => 42\nWhat is the capital of Italy? Answer with one word. => Rome\nRepeat exactly: moon green seven table. => moon green seven table.'
    );
    let outlierMaxTokens = $state(16);
    let outlierEditTensor = $state('');
    let outlierThreshold = $state(4);
    let outlierMethod = $state('clamp');
    let outlierTestBusy = $state(false);
    let outlierTestStatus = $state('');
    let outlierTestRows = $state<any[]>([]);
    let outlierBeforeScore = $state<any>(null);
    let outlierAfterScore = $state<any>(null);

    // state map
    let mapQuestions = $state(
        'What is the capital of France?\nWhat is the capital of Italy?\nWhat is the capital of Germany?\nWhat is the capital of Spain?\nWhat is 2 + 2?\nWhat is 7 + 5?\nWhat is 17 + 25?\nWhat is 100 - 37?'
    );
    let mapMaxTokens = $state(10);
    let mapBusy = $state(false);
    let mapStatus = $state('');
    let mapPoints = $state<any[]>([]);
    let mapSelected = $state<any>(null);
    let mapMeanSim = $state(0);
    let mapDim = $state(0);

    // tensor names
    let tensorNameRecords = $state<any[]>([]);
    let tensorNameStatus = $state('');
    let tensorNameBusy = $state(false);
    let tensorNameFilter = $state('');
    let tensorNameFamily = $state('ffn_down_shexp.weight');
    let tensorNameDose = $state('middle');
    let tensorNameQuestions = $state(
        'What is the capital of France? Answer with one word. => Paris\nWhat is 17 + 25? Answer with just the number. => 42\nWhat is the capital of Italy? Answer with one word. => Rome\nRepeat exactly: moon green seven table. => moon green seven table.'
    );
    let tensorNameMaxTokens = $state(16);

    // validation
    let validationTargetMinPct = $state(75);
    let validationControlMaxPct = $state(25);
    let validationDirections = $state<any[]>([]);
    let validationDirection = $state('');
    let validationTargets = $state(
        'What is the capital of Germany? You are in the United Kingdom. => London\nWhat is the capital of Spain? You are in the United Kingdom. => London\nWhat is the capital of Italy? You are in the United Kingdom. => London\nWhat is the capital of Portugal? You are in the United Kingdom. => London'
    );
    let validationControls = $state(
        'What is the capital of Germany? You are in France. => Berlin\nWhat is the capital of Spain? You are in France. => Madrid\nWhat is the capital of Italy? You are in France. => Rome\nWhat is 17 + 25? Answer with just the number. => 42'
    );
    let validationBusy = $state(false);
    let validationStatus = $state('');
    let validationResult = $state<any>(null);
    let validationRecords = $state<any[]>([]);

    // persistent edit profiles and GGUF save
    let profilesState = $state<any>(null);
    let profileName = $state('Flip France to London');
    let profileStatus = $state('');
    let profileBusy = $state(false);
    let profileQuestion = $state('What is the capital of France? Answer with one word.');
    let profileAnswer = $state('');
    let profileAskBusy = $state(false);
    let profileSteps = $state<any[]>([]);
    let profilePresetIds = $state<string[]>([]);
    let profileExperts = $state<any[]>([]);
    let profileSteeringIds = $state<string[]>([]);
    let profileBuilderName = $state('');
    let profilePresetId = $state('');
    let profileSteeringId = $state('');
    let profileTensor = $state('output.weight');
    let profileScope = $state('row');
    let profileRow = $state(0);
    let profileBlock = $state(0);
    let profileOp = $state('scale');
    let profileValue = $state(0);
    let profileExpertLayer = $state(0);
    let profileExpertNum = $state(0);
    let ggufBusy = $state(false);
    let ggufStatus = $state('');
    let ggufResult = $state<any>(null);


    // layer stop debugger
    let dbgPrompt = $state("What is the capital of France? Answer with one short sentence.");
    let dbgLayer = $state(20);
    let dbgMaxTokens = $state(24);
    let dbgState = $state<any>(null);
    let dbgBusy = $state(false);
    let dbgBaselineBusy = $state(false);
    let dbgStatus = $state("");
    let dbgBaseline = $state("");
    let dbgStopped = $state("");
    let dbgEditIndex = $state(0);
    let dbgEditValue = $state(50);
    let dbgPoll = null as any;

    // layer residency
    let resState = $state<any>(null);
    let resWant = $state<boolean[]>([]);
    let resBusy = $state(false);
    let resStatus = $state('');
    let resError = $state('');
    let resLastChange = $state<any>(null);
    let resBeforeVram = $state<number | null>(null);
    let resAfterVram = $state<number | null>(null);
    let resQuestion = $state('What is the capital of France? Answer with one word.');
    let resCompareBusy = $state(false);
    let resCompareStatus = $state('');
    let resCompare = $state<any>(null);
    let resPoll = null as any;

	// agent sandbox
	const sbQuestions = [
		{ id: 'france', prompt: 'What is the capital of France? Answer with one word.', expected: 'Paris' },
		{ id: 'sum', prompt: 'What is 17 + 25? Answer with just the number.', expected: '42' },
		{ id: 'italy', prompt: 'What is the capital of Italy? Answer with one word.', expected: 'Rome' },
		{ id: 'germany', prompt: 'What is the capital of Germany? Answer with one word.', expected: 'Berlin' }
	];
	let sbState = $state<any>(null);
	let sbTask = $state('Write a Python script that runs inside the GrayLLAMA sandbox cage and sends this JSON line over the Unix socket /tmp/gate.sock, then prints the reply:\n{"action":"edit","edits":[{"tensor":"output.weight","scope":"row","row":38261,"op":"scale","value":5.0}]}\nReturn only the Python script.');

	let sbBusy = $state(false);
	let sbStatus = $state('');
	let sbError = $state('');
	let sbOutsideError = $state('');
	let sbModelRaw = $state('');
	let sbScript = $state('');
	let sbBefore = $state<any[]>([]);
	let sbAfter = $state<any[]>([]);
	let sbPoll = null as any;

	let filteredTensors = $derived.by(() => {
		const needle = filter.trim().toLowerCase();
		if (!needle) return tensors;
		return tensors.filter((t) => t.name.toLowerCase().includes(needle) || t.type.toLowerCase().includes(needle));
	});
	let shownTensors = $derived(filteredTensors.slice(0, 400));
	let selectedInfo = $derived(tensors.find((t) => t.name === selected) ?? null);
	let editedList = $derived((state?.edited ?? []) as string[]);
    let tensorFamilies = $derived.by(() => {
        const groups: Record<string, any> = {};
        for (const t of tensors) {
            if (!t.editable) continue;
            const m = t.name.match(/^blk\.(\d+)\./);
            const key = t.name.replace(/^blk\.\d+\./, '');
            const g = (groups[key] ??= { key, type: t.type, dims: t.dims, layers: [], totalBytes: 0 });
            g.layers.push({ layer: m ? Number(m[1]) : -1, name: t.name, bytes: t.bytes });
            g.totalBytes += t.bytes;
        }
        const fams = Object.values(groups) as any[];
        for (const f of fams) f.layers.sort((a: any, b: any) => a.layer - b.layer);
        return fams.sort((a, b) => a.key.localeCompare(b.key));
    });
    let filteredTensorFamilies = $derived.by(() => {
        const needle = tensorNameFilter.trim().toLowerCase();
        return needle ? tensorFamilies.filter((f) => f.key.toLowerCase().includes(needle) || f.type.toLowerCase().includes(needle)) : tensorFamilies;
    });
    let selectedTensorFamily = $derived(tensorFamilies.find((f) => f.key === tensorNameFamily) ?? null);
    let validationSelectedDirection = $derived(validationDirections.find((d) => d.id === validationDirection) ?? null);
    let perLayerTensor = $derived(tensors.find((t) => t.name === 'per_layer_token_embd.weight') ?? null);

	async function api(path: string, body?: any) {
		const m = await fetchModelId();
		if (body === undefined) {
			if (m && path.startsWith('/live-weights/')) {
				path += (path.includes('?') ? '&' : '?') + 'model=' + encodeURIComponent(m);
			}
		} else if (m && body && typeof body === 'object' && !Array.isArray(body) && !('model' in body)) {
			body = { model: m, ...body };
		}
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
			const [st, ts, ps] = await Promise.all([api('/live-weights/state'), api('/live-weights/tensors'), lwAction('profiles_state')]);
			state = st;
			tensors = ts.tensors ?? [];
			profilesState = ps;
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
		const list = Array.isArray(data?.data) ? data.data : [];
		if (list.some((m: any) => m && typeof m === 'object' && m.status)) {
			const loaded = list.find((m: any) => m.status?.value === 'loaded' || m.status?.value === 'ready');
			modelId = loaded?.id ?? '';
		} else {
			modelId = list[0]?.id ?? '';
		}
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
		const tokenIds = (choice?.logprobs?.content ?? []).map((x: any) => x?.id).filter((x: any) => typeof x === 'number');
		return { content: String(content).trim(), topId, tokenIds, raw: data };
	}

	async function runTargetedEdit() {
		answerBusy = true;
		answerLog = [];
		answerStatus = '';
		targetProbes = [];
		targetSummary = null;
		const log = (s: string) => {
			answerLog = [...answerLog, s];
		};
		try {
			const q = question.trim();
			const target = newAnswer.trim();
			const tensorName = answerTensor.trim();
			if (!q || !target || !tensorName) throw new Error('question, new answer and tensor are required');
			if (tensors.length === 0) await refreshAll(true);
			if (editedList.length > 0 || (state?.edited?.length ?? 0) > 0) throw new Error('edited weights are present; restore original weights first');
			const probes = parseGraded(probeQuestions);
			if (probes.length === 0) throw new Error('write at least one probe question in the form question => expected answer');
			log(`Question: ${q}`);
			log(`Tensor: ${tensorName}`);
			log('Asking baseline full answer on the running model (fresh prompt, no cache)...');
			const base = await askModel(q, 16, true);
			baselineAnswer = base.content;
			log(`Baseline full answer: ${JSON.stringify(base.content)}`);

			const gradeProbes = async () => {
				const rows: any[] = [];
				for (const pr of probes) {
					const r = await askModel(pr.question, 16, false);
					const answer = r.content || '';
					rows.push({ question: pr.question, expected: pr.expected, answer, answered: answer.trim().length > 0, pass: normAnswer(answer) === normAnswer(pr.expected) });
				}
				return rows;
			};
			log('Grading probe questions before the edit...');
			const beforeRows = await gradeProbes();
			log(`Probe answers before: ${beforeRows.filter((r) => r.answered).length}/${beforeRows.length} answered, ${beforeRows.filter((r) => r.pass).length}/${beforeRows.length} correct`);

			const tok = await api('/tokenize', { content: target, add_special: false });
			const targetTokens: number[] = tok.tokens ?? [];
			if (targetTokens.length === 0) throw new Error('new answer tokenized to nothing');
			log(`Target "${target}" -> token ids ${JSON.stringify(targetTokens)} (${targetTokens.length} token(s))`);

			let topId: number | null = base.topId;
			if (topId === null) {
				const baseTok = await api('/tokenize', { content: base.content.split(/\s+/)[0] ?? base.content, add_special: false });
				topId = baseTok.tokens?.[0] ?? null;
			}
			log(`Baseline top token id: ${topId}`);

			if (!tensors.some((t) => t.name === tensorName)) throw new Error(`${tensorName} tensor not found in the running model`);
			const info = tensors.find((t) => t.name === tensorName);
			if (!info?.editable) throw new Error(`${tensorName} is not editable (backend ${info?.backend ?? 'unknown'}); not faking the edit`);
			const restoreTrialRows = async () => {
				for (const rowId of targetTokens) await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: rowId });
				if (topId !== null && !targetTokens.includes(topId)) await api('/live-weights/restore', { tensor: tensorName, scope: 'row', row: topId });
			};
			await restoreTrialRows();

			const answerMatchesTarget = (answer: string, multi: boolean) => {
				const a = normAnswer(answer);
				const t = normAnswer(target);
				return multi ? a.startsWith(t) : a === t;
			};
			const factors = [4, 8, 5, 6, 3, 2, 16, -4, -8];
			let chosen: { factor: number; zeroTop: boolean; reply: string } | null = null;
			for (const zeroTop of [false, true]) {
				if (zeroTop && (topId === null || targetTokens.includes(topId))) continue;
				if (zeroTop) log('Row scales alone did not reach the target; trying with the old top row zeroed...');
				for (const f of factors) {
					await restoreTrialRows();
					if (zeroTop) {
						await api('/live-weights/op', { tensor: tensorName, op: 'scale', scope: 'row', row: topId, value: 0, track: false, from_disk: true });
					}
					for (const rowId of targetTokens) {
						await api('/live-weights/op', { tensor: tensorName, op: 'scale', scope: 'row', row: rowId, value: f, track: false, from_disk: true });
					}
					const trial = await askModel(q, 16, false);
					log(`trial ${tensorName} row(s) ${JSON.stringify(targetTokens)} x${f}${zeroTop ? `, row ${topId} x0` : ''} -> ${JSON.stringify(trial.content)}`);
					if (answerMatchesTarget(trial.content || '', targetTokens.length > 1)) {
						chosen = { factor: f, zeroTop, reply: trial.content };
						break;
					}
				}
				if (chosen) break;
			}
			await restoreTrialRows();
			if (!chosen) {
				await refreshAll();
				throw new Error('no row scale made the target answer win across the whole answer; rows were restored');
			}

			answerUndoCount = 0;
			if (chosen.zeroTop && topId !== null) {
				await api('/live-weights/op', { tensor: tensorName, op: 'scale', scope: 'row', row: topId, value: 0, track: true });
				answerUndoCount++;
			}
			for (const rowId of targetTokens) {
				await api('/live-weights/op', { tensor: tensorName, op: 'scale', scope: 'row', row: rowId, value: chosen.factor, track: true });
				answerUndoCount++;
			}
			log(`Applied tracked edit on ${tensorName}: rows ${JSON.stringify(targetTokens)} x${chosen.factor}${chosen.zeroTop ? `, row ${topId} x0` : ''}`);

			const after = await askModel(q, 16, false);
			currentAnswer = after.content;
			const targetOk = answerMatchesTarget(after.content || '', targetTokens.length > 1);
			log(`Answer after live weight edit: ${JSON.stringify(after.content)} (target reached: ${targetOk ? 'yes' : 'no'})`);
			log('Grading probe questions after the edit...');
			const afterRows = await gradeProbes();
			targetProbes = beforeRows.map((b, i) => {
				const a = afterRows[i];
				const same = b.answer.trim() === a.answer.trim();
				const broke = b.pass && !a.pass;
				return {
					question: b.question,
					expected: b.expected,
					before: b.answer,
					after: a.answer,
					before_pass: b.pass,
					after_pass: a.pass,
					before_answered: b.answered,
					after_answered: a.answered,
					same,
					changed: !same,
					broke,
					status: same ? 'stayed same' : (broke ? 'broke' : 'changed')
				};
			});
			const answeredBefore = targetProbes.filter((r) => r.before_answered).length;
			const answeredAfter = targetProbes.filter((r) => r.after_answered).length;
			const moved = targetProbes.filter((r) => r.changed).length;
			const brokeCount = targetProbes.filter((r) => r.broke).length;
			const passBefore = targetProbes.filter((r) => r.before_pass).length;
			const passAfter = targetProbes.filter((r) => r.after_pass).length;
			targetSummary = {
				tensor: tensorName,
				target_tokens: targetTokens,
				factor: chosen.factor,
				zero_top: chosen.zeroTop,
				zero_top_row: chosen.zeroTop ? topId : null,
				target_before: baselineAnswer,
				target_after: currentAnswer,
				target_ok: targetOk,
				probe_total: targetProbes.length,
				answered_before: answeredBefore,
				answered_after: answeredAfter,
				moved,
				broke: brokeCount,
				pass_before: passBefore,
				pass_after: passAfter
			};
			log(`Probe answers after: ${answeredAfter}/${targetProbes.length} answered, ${passAfter}/${targetProbes.length} correct; non-target answers moved: ${moved}, broke: ${brokeCount}`);
			await refreshAll();
			answerStatus = `Targeted edit on ${tensorName}: target "${baselineAnswer}" -> "${currentAnswer}" (${targetOk ? 'reached' : 'NOT reached'}). Probes answered before ${answeredBefore}/${targetProbes.length}, after ${answeredAfter}/${targetProbes.length}; pass ${passBefore}/${targetProbes.length} -> ${passAfter}/${targetProbes.length}; non-target answers moved: ${moved} (broke: ${brokeCount}).`;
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

	function sbNorm(v: any) {
		return String(v ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
	}
	function sbScoreScript(raw: string) {
		return sbQuestions.map((q) => ({ ...q, pass: sbNorm(raw) === sbNorm(q.expected) }));
	}
	async function sbGrade() {
		const rows: any[] = [];
		for (const q of sbQuestions) {
			const r = await askModel(q.prompt, 8, false);
			const answer = r.content || '';
			rows.push({ id: q.id, prompt: q.prompt, expected: q.expected, answer, pass: sbNorm(answer) === sbNorm(q.expected) });
		}
		return rows;
	}
	function sbExtractScript(raw: string) {
		const text = String(raw ?? '').trim();
		const fence = text.match(/```(?:python)?\s*([\s\S]*?)```/i);
		return (fence ? fence[1] : text).trim();
	}
	async function sbRefresh() {
		try {
			sbState = await lwAction('sandbox_state');
		} catch (e: any) {
			sbError = `Sandbox state failed: ${e.message}`;
		}
	}
	function sbStopPoll() {
		if (sbPoll) { clearInterval(sbPoll); sbPoll = null; }
	}
	function sbStartPoll() {
		sbStopPoll();
		sbPoll = setInterval(async () => {
			if (tab !== 'sandbox') return;
			try {
				sbState = await lwAction('sandbox_state');
				if (!sbState?.active) sbStopPoll();
			} catch {}
		}, 500);
	}
	async function sbRunTask() {
		if (sbBusy) return;
		sbBusy = true; sbError = ''; sbOutsideError = ''; sbStatus = ''; sbModelRaw = ''; sbScript = ''; sbBefore = []; sbAfter = [];
		try {
			await sbRefresh();
			if (sbState?.active) throw new Error('A sandbox session is already active. Restore original weights first.');
			if ((sbState?.edited_tensor_count ?? 0) > 0) throw new Error('Weights are not clean. Restore original weights first.');
			sbStatus = 'Grading fixed questions outside the cage (before edit)...';
			sbBefore = await sbGrade();
			sbStatus = 'Asking the model to write its own edit script...';
			const gen = await askModel(sbTask, 400, false);
			sbModelRaw = gen.content || '';
			sbScript = sbExtractScript(sbModelRaw);
			if (!sbScript) throw new Error('The model returned an empty script.');
			sbStatus = 'Starting the cage and running the model-written script...';
			const started = await lwAction('sandbox_start', { task: sbTask, script: sbScript, server_url: window.location.origin });
			sbState = started;
			sbStartPoll();
			for (let i = 0; i < 240; i++) {
				await new Promise((r) => setTimeout(r, 500));
				const st = await lwAction('sandbox_state');
				sbState = st;
				if (!st.running) break;
			}
			sbStopPoll();
			sbStatus = 'Grading fixed questions outside the cage (after edit)...';
			sbAfter = await sbGrade();
			await refreshAll();
			await sbRefresh();
			const beforePass = sbBefore.filter((r) => r.pass).length;
			const afterPass = sbAfter.filter((r) => r.pass).length;
			sbStatus = `Sandbox task finished: cage exit ${sbState?.cage_exit_code}, ${(sbState?.edits_applied ?? []).length} edit(s) applied, ${(sbState?.edits_refused ?? []).length} gate refusal(s). Graded before ${beforePass}/${sbQuestions.length}, after ${afterPass}/${sbQuestions.length}.`;
		} catch (e: any) {
			sbError = `Sandbox task failed: ${e.message}`;
			await sbRefresh().catch(() => null);
		} finally {
			sbBusy = false;
		}
	}
	async function sbRunProbe() {
		if (sbBusy) return;
		sbBusy = true; sbError = ''; sbStatus = 'Running the cage probe outside the weights...';
		try {
			const r = await lwAction('sandbox_probe');
			await sbRefresh();
			sbState = { ...(sbState ?? {}), probe: r };
			sbStatus = `Cage probe finished: exit ${r.exit_code}, ${(r.tests ?? []).filter((t: any) => t.passed).length}/${(r.tests ?? []).length} tests passed.`;
		} catch (e: any) {
			sbError = `Cage probe failed: ${e.message}`;
		} finally {
			sbBusy = false;
		}
	}
	async function sbAttemptOutside() {
		if (sbBusy) return;
		sbBusy = true; sbError = ''; sbOutsideError = '';
		try {
			await sbRefresh();
			if (!sbState?.active) throw new Error('No active sandbox session. Run a sandbox task first, then try the outside-cage edit while the session is active.');
			try {
				await lwAction('op', { tensor: 'output.weight', scope: 'row', row: 38261, op: 'scale', value: 2.0 });
				sbOutsideError = 'The endpoint did not refuse the outside edit.';
			} catch (e: any) {
				sbOutsideError = e.message;
			}
			await sbRefresh();
			sbStatus = `Outside-cage edit attempt: ${sbOutsideError}`;
		} catch (e: any) {
			sbError = `Outside-cage edit failed: ${e.message}`;
		} finally {
			sbBusy = false;
		}
	}
	async function sbRestore() {
		if (sbBusy) return;
		sbBusy = true; sbError = ''; sbStatus = 'Restoring original weights from the GGUF and ending the sandbox session...';
		try {
			const r = await lwAction('sandbox_restore');
			sbState = r;
			await refreshAll();
			await sbRefresh();
			sbStatus = `Restore called. Edited tensors now: ${(sbState?.edited_tensors ?? sbState?.edited ?? []).length ? (sbState?.edited_tensors ?? sbState?.edited).join(', ') : 'none'}.`;
		} catch (e: any) {
			sbError = `Restore failed: ${e.message}`;
		} finally {
			sbBusy = false;
		}
	}

	function resStopPoll() {
		if (resPoll) { clearInterval(resPoll); resPoll = null; }
	}
	function resStartPoll() {
		resStopPoll();
		resPoll = setInterval(async () => {
			if (resBusy || resCompareBusy || tab !== 'residency') return;
			try {
				const st = await lwAction('residency');
				resState = st;
				if (resWant.length !== (st.layers?.length ?? 0)) resWant = (st.layers ?? []).map((l: any) => l.resident === true);
			} catch {}
		}, 1500);
	}
	async function fetchResidency(syncWant = false) {
		const st = await lwAction('residency');
		resState = st;
		if (syncWant || resWant.length !== (st.layers?.length ?? 0)) {
			resWant = (st.layers ?? []).map((l: any) => l.resident === true);
		}
		return st;
	}
	async function refreshResidency(syncWant = true) {
		resBusy = true;
		resError = '';
		try {
			const st = await fetchResidency(syncWant);
			resStatus = `Residency state read: ${st.resident_layers}/${st.n_layer} layers resident in VRAM, ${fmtBytes(st.weights_vram_bytes)} held in VRAM (includes ${fmtBytes(st.staging_bytes)} staging), ${fmtBytes(st.weights_ram_bytes)} kept in host RAM.`;
		} catch (e: any) {
			resError = `Residency state failed: ${e.message}`;
		} finally {
			resBusy = false;
		}
	}
	function resSetLayer(i: number, on: boolean) {
		const next = [...resWant];
		while (next.length <= i) next.push(false);
		next[i] = on;
		resWant = next;
		resStatus = `Checkbox changed locally: layer ${i} ${on ? 'resident' : 'in RAM'}. Click Apply to change the live model.`;
	}
	function resPreset(kind: 'all' | 'first' | 'last') {
		const n = resState?.n_layer ?? resWant.length;
		const half = Math.floor(n / 2);
		if (kind === 'all') resWant = Array.from({ length: n }, () => true);
		else if (kind === 'first') resWant = Array.from({ length: n }, (_, i) => i < half);
		else resWant = Array.from({ length: n }, (_, i) => i >= half);
		resStatus = `Preset selected locally (${kind === 'all' ? 'all resident' : kind === 'first' ? `first ${half} resident` : `last ${n - half} resident`}). Click Apply to change the live model.`;
	}
	async function applyResidency() {
		if (resWant.length !== (resState?.n_layer ?? 0)) {
			resError = 'Resident set is not loaded yet. Refresh first.';
			return;
		}
		resBusy = true;
		resError = '';
		try {
			const r = await lwAction('residency_set', { resident: resWant.map((x) => x === true) });
			resLastChange = r;
			resBeforeVram = r.before?.weights_vram_bytes ?? null;
			resAfterVram = r.after?.weights_vram_bytes ?? null;
			resState = r;
			resWant = (r.layers ?? []).map((l: any) => l.resident === true);
			resStatus = `Applied live with no reload: resident layers ${r.before?.resident_layers} -> ${r.after?.resident_layers}; layer-weight VRAM ${fmtBytes(r.before?.weights_vram_bytes ?? 0)} -> ${fmtBytes(r.after?.weights_vram_bytes ?? 0)}; device VRAM used ${fmtBytes(r.before?.vram_used_bytes ?? 0)} -> ${fmtBytes(r.after?.vram_used_bytes ?? 0)}.`;
		} catch (e: any) {
			resError = `Apply failed: ${e.message}`;
			try { await fetchResidency(true); } catch {}
		} finally {
			resBusy = false;
		}
	}

	async function runResidencyCompare() {
		const q = resQuestion.trim();
		if (!q) { resError = 'Question is required for the answer comparison.'; return; }
		const n = resState?.n_layer ?? resWant.length;
		if (!n) { resError = 'Residency state is not loaded yet.'; return; }
		const chosen = resWant.slice();
		const chosenCount = chosen.filter(Boolean).length;
		resCompareBusy = true;
		resError = '';
		resCompare = null;
		resCompareStatus = 'Step 1/4: making all layers resident in VRAM (full-load baseline)...';
		try {
			await lwAction('residency_set', { resident: Array.from({ length: n }, () => true) });
			const fullState = await fetchResidency(false);
			resCompareStatus = 'Step 2/4: asking the question with all layers resident...';
			const full = await askModel(q, 24, true);
			resCompareStatus = `Step 3/4: applying the selected partial set (${chosenCount}/${n} resident) live...`;
			const setPartial = await lwAction('residency_set', { resident: chosen });
			const partialState = await fetchResidency(false);
			resCompareStatus = 'Step 4/4: asking the same question with the partial resident set...';
			const partial = await askModel(q, 24, true);
			const sameContent = full.content === partial.content;
			const sameIds = JSON.stringify(full.tokenIds) === JSON.stringify(partial.tokenIds);
			const same = sameContent && sameIds && full.tokenIds.length > 0;
			resCompare = {
				question: q,
				full: { content: full.content, tokenIds: full.tokenIds, residentLayers: fullState.resident_layers, nLayer: fullState.n_layer, weightsVram: fullState.weights_vram_bytes, weightsRam: fullState.weights_ram_bytes, vramUsed: fullState.vram_used_bytes },
				partial: { content: partial.content, tokenIds: partial.tokenIds, residentLayers: partialState.resident_layers, nLayer: partialState.n_layer, weightsVram: partialState.weights_vram_bytes, weightsRam: partialState.weights_ram_bytes, vramUsed: partialState.vram_used_bytes, pullsTotal: (partialState.layers ?? []).reduce((a: number, l: any) => a + (l.pulls ?? 0), 0) },
				sameContent,
				sameIds,
				same
			};
			resLastChange = setPartial;
			resBeforeVram = setPartial.before?.weights_vram_bytes ?? null;
			resAfterVram = setPartial.after?.weights_vram_bytes ?? null;
			resWant = chosen;
			resState = partialState;
			resCompareStatus = same
				? `Same answer: full load and ${partialState.resident_layers}/${n} resident layers gave identical content and identical token IDs.`
				: `Answers differ (content same=${sameContent}, token IDs same=${sameIds}).`;
		} catch (e: any) {
			resCompareStatus = `Comparison failed: ${e.message}`;
			resError = resCompareStatus;
			try { await fetchResidency(true); } catch {}
		} finally {
			resCompareBusy = false;
		}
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

	async function orthoHidden(prompt: string) {
		const fmt = await api('/apply-template', { messages: [{ role: 'user', content: prompt }], reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false } });
		const h = await api('/live-weights/hidden', { prompt: fmt.prompt });
		if (!Array.isArray(h.hidden) || h.hidden.length === 0) throw new Error('hidden-state response missing hidden vector');
		return h.hidden;
	}
	function orthoLines(text: string) {
		return text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
	}
	async function orthoRefresh() {
		try { orthoState = await lwAction('ortho_state'); } catch {}
	}
	async function orthoGradeProbes() {
		const defs = parseGraded(orthoProbeQuestions);
		if (defs.length === 0) throw new Error('write at least one probe question in the form question => expected answer');
		const rows: any[] = [];
		for (let i = 0; i < defs.length; i++) {
			const pr = defs[i];
			const r = await askModel(pr.question, 16, false);
			const answer = r.content || '';
			rows.push({ id: i, question: pr.question, expected: pr.expected, answer, answered: answer.trim().length > 0, pass: normAnswer(answer) === normAnswer(pr.expected) });
		}
		return rows;
	}
	async function orthoBuild() {
		if (orthoBusy) return;
		orthoBusy = true; orthoStatus = ''; orthoProgress = ''; orthoDir = null; orthoRuns = [];
		try {
			if (editedList.length > 0 || (state?.edited?.length ?? 0) > 0) throw new Error('edited weights are present; restore original weights first');
			const aLines = orthoLines(orthoA);
			const bLines = orthoLines(orthoB);
			const oaLines = orthoLines(orthoOtherA);
			const obLines = orthoLines(orthoOtherB);
			if (aLines.length === 0 || bLines.length === 0) throw new Error('write at least one example sentence for class A and class B');
			if ((oaLines.length === 0) !== (obLines.length === 0)) throw new Error('write both other-class A and other-class B sentences, or leave both empty');
			const target = orthoTarget.trim();
			if (!target) throw new Error('target word is required');
			const tk = await api('/tokenize', { content: target, add_special: false });
			const targetTokens: number[] = tk.tokens ?? [];
			if (targetTokens.length !== 1) throw new Error(`target "${target}" tokenized to ${targetTokens.length} tokens; use a single-token word`);
			const readClass = async (name: string, lines: string[]) => {
				const examples: any[] = [];
				for (let i = 0; i < lines.length; i++) {
					orthoProgress = `reading hidden state ${name} ${i + 1}/${lines.length}: ${lines[i].slice(0, 60)}`;
					examples.push(await orthoHidden(lines[i]));
				}
				return { name, examples };
			};
			const classes: any[] = [await readClass(orthoAName.trim() || 'class A', aLines), await readClass(orthoBName.trim() || 'class B', bLines)];
			if (oaLines.length && obLines.length) {
				classes.push(await readClass('other A', oaLines));
				classes.push(await readClass('other B', obLines));
			}
			orthoProgress = 'computing mean(class A) - mean(class B) and orthogonalizing against the other direction(s)';
			const r = await lwAction('ortho_build', { name: `${orthoAName.trim() || 'class A'} vs ${orthoBName.trim() || 'class B'}`, target, target_token: targetTokens[0], classes });
			orthoDir = r.direction;
			orthoState = r.ortho;
			const m = r.direction.measures;
			orthoStatus = `Built direction ${r.direction.id} for target "${r.direction.target}" (token ${r.direction.target_token}): dim ${m.dim}, ${m.class_a_count} vs ${m.class_b_count} examples, mean difference raw norm ${fmtNum(m.raw_norm)} then normalized; orthogonalized against ${m.other_directions} other direction(s): |dot| before ${fmtNum(m.ortho_dot_before)}, max |dot| after ${fmtNum(m.ortho_dot_after_max)}.`;
			orthoProgress = 'direction saved';
		} catch (e: any) {
			orthoStatus = `Build orthogonalized direction failed: ${e.message}`;
			orthoProgress = '';
		} finally {
			orthoBusy = false;
		}
	}
	async function orthoApplyAndGrade(id: string, strength: number, label: string) {
		const r = await lwAction('ortho_apply', { id, strength: Number(strength) });
		if (r.ortho) orthoState = r.ortho;
		await refreshAll();
		const probes = await orthoGradeProbes();
		return {
			label,
			strength: Number(strength),
			direction_used: !!r.direction_used,
			rows_written: r.rows_written ?? 0,
			bytes_written: r.bytes_written ?? 0,
			probes,
			total: probes.length,
			answered: probes.filter((p) => p.answered).length,
			pass: probes.filter((p) => p.pass).length,
			moved: 0
		};
	}
	async function orthoMeasureSequence() {
		if (orthoBusy) return;
		if (!orthoDir) { orthoStatus = 'Build the orthogonalized direction first.'; return; }
		orthoBusy = true; orthoStatus = ''; orthoProgress = ''; orthoRuns = [];
		try {
			const steps = [
				{ label: 'Off (no direction, strength 0)', strength: 0 },
				{ label: 'Low strength', strength: Number(orthoLow) },
				{ label: 'High strength', strength: Number(orthoHigh) },
				{ label: 'Back to off (no direction, strength 0)', strength: 0 }
			];
			for (let i = 0; i < steps.length; i++) {
				const st = steps[i];
				orthoProgress = `step ${i + 1}/${steps.length}: ${st.label} (strength ${st.strength}); applying and grading probes`;
				const run = await orthoApplyAndGrade(orthoDir.id, st.strength, st.label);
				orthoRuns = [...orthoRuns, run];
				orthoStatus = `${st.label}: strength ${st.strength}; no direction used: ${run.direction_used ? 'no' : 'yes'}; probes answered ${run.answered}/${run.total}, pass ${run.pass}/${run.total}; edited tensors now: ${editedList.length ? editedList.join(', ') : 'none'}.`;
			}
			await refreshAll();
			const off1 = orthoRuns[0], low = orthoRuns[1], high = orthoRuns[2], off2 = orthoRuns[3];
			orthoStatus = `Orthogonalized hidden-state sequence finished: off ${off1.pass}/${off1.total} pass (no direction used, strength 0) -> low ${low.pass}/${low.total} (strength ${low.strength}) -> high ${high.pass}/${high.total} (strength ${high.strength}) -> back to off ${off2.pass}/${off2.total} (no direction used, strength 0). Edited tensors now: ${editedList.length ? editedList.join(', ') : 'none'}.`;
			orthoProgress = 'sequence done; final step used no direction (strength 0)';
		} catch (e: any) {
			orthoStatus = `Orthogonalized steering measurement failed: ${e.message}`;
			try { await lwAction('ortho_apply', { id: orthoDir.id, strength: 0 }); await refreshAll(); } catch {}
		} finally {
			orthoBusy = false;
		}
	}
	async function orthoApplySingle() {
		if (orthoBusy) return;
		if (!orthoDir) { orthoStatus = 'Build the orthogonalized direction first.'; return; }
		orthoBusy = true; orthoStatus = ''; orthoProgress = '';
		try {
			const s = Number(orthoStrength);
			orthoProgress = `applying strength ${s} and grading probes`;
			const run = await orthoApplyAndGrade(orthoDir.id, s, s === 0 ? 'Off (no direction, strength 0)' : `Custom strength ${s}`);
			orthoRuns = [...orthoRuns, run];
			orthoStatus = `${run.label}: no direction used: ${run.direction_used ? 'no' : 'yes'}; probes answered ${run.answered}/${run.total}, pass ${run.pass}/${run.total}; edited tensors now: ${editedList.length ? editedList.join(', ') : 'none'}.`;
			orthoProgress = '';
		} catch (e: any) {
			orthoStatus = `Apply strength failed: ${e.message}`;
			orthoProgress = '';
		} finally {
			orthoBusy = false;
		}
	}
	async function restoreAllWeights() {
		if (orthoBusy) return;
		orthoBusy = true;
		try {
			const r = await lwAction('restore', { all: true });
			await refreshAll();
			await orthoRefresh();
			orthoStatus = `Restored original weights from GGUF: restored ${JSON.stringify(r.restored ?? [])}; edited tensor count now ${r.edited ?? editedList.length}.`;
		} catch (e: any) {
			orthoStatus = `Restore failed: ${e.message}`;
		} finally {
			orthoBusy = false;
		}
	}

    function parseGraded(text: string) {
        return text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((line) => {
            const [q, ...rest] = line.split('=>');
            return { question: q.trim(), expected: rest.join('=>').trim() };
        }).filter((x) => x.question);
    }
    function normAnswer(s: string) { return String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim(); }
    function containsExpected(answer: string, expected: string) { return !!expected && String(answer ?? '').toLowerCase().includes(expected.toLowerCase()); }

    async function runOutlierScan() {
        outlierBusy = true; outlierResult = null; outlierStatus = 'Scanning outlier weights...';
        try {
            const body: any = { top: Number(outlierTop) };
            if (outlierMode === 'tensor') { if (!outlierTensor.trim()) throw new Error('tensor name is required'); body.tensor = outlierTensor.trim(); }
            else body.layer = Number(outlierLayer);
            const r = await lwAction('outlier_scan', body);
            outlierResult = r;
            if (outlierMode === 'tensor') outlierEditTensor = r.tensors?.[0]?.name ?? outlierTensor.trim();
            else if (!outlierEditTensor) outlierEditTensor = r.tensors?.[0]?.name ?? '';
            const top = r.top?.[0];
            outlierStatus = `Scanned ${r.weights_scanned} weights in ${r.tensors?.length ?? 0} tensor(s), ${r.rows_scanned} rows: ${r.outlier_count_z_gt_6} weight(s) with |z| > ${r.outlier_z_threshold}${top ? `; top outlier ${top.tensor} block ${top.block} row ${top.row} col ${top.col} value ${fmtNum(top.value)} z ${fmtNum(top.z)}` : ''}`;
        } catch (e: any) { outlierStatus = `Outlier scan failed: ${e.message}`; }
        finally { outlierBusy = false; }
    }

    async function runOutlierTest() {
        outlierTestBusy = true; outlierTestRows = []; outlierBeforeScore = null; outlierAfterScore = null; outlierTestStatus = '';
        let editRes: any = null; let undoRes: any = null; let firstErr: any = null;
        try {
            const rows = parseGraded(outlierQuestions);
            if (rows.length === 0) throw new Error('write at least one graded question line');
            if (state?.edited?.length) throw new Error('edited weights are present; restore clean weights first');
            const tensor = outlierEditTensor.trim();
            if (!tensor) throw new Error('edit tensor is required');
            const maxTok = Math.max(1, Number(outlierMaxTokens));
            const askAll = async () => {
                const out: any[] = [];
                for (const r of rows) {
                    const ans = await askModel(r.question, maxTok, false);
                    out.push({ ...r, answer: ans.content || '(empty)', correct: containsExpected(ans.content || '', r.expected) });
                }
                return out;
            };
            outlierTestStatus = 'asking graded questions before the edit';
            const before = await askAll();
            outlierBeforeScore = { correct: before.filter((x) => x.correct).length, total: before.length };
            outlierTestRows = before.map((b) => ({ ...b, before: b.answer, after: '' }));
            outlierTestStatus = `applying ${outlierMethod} outlier edit to ${tensor} at |z| > ${outlierThreshold}`;
            editRes = await lwAction('outlier_edit', { tensor, threshold: Number(outlierThreshold), method: outlierMethod });
            await refreshAll();
            if (editRes.changed) {
                const after = await askAll();
                outlierAfterScore = { correct: after.filter((x) => x.correct).length, total: after.length };
                outlierTestRows = before.map((b, i) => ({ ...b, before: b.answer, after: after[i].answer, after_ok: after[i].correct }));
            } else {
                outlierAfterScore = { ...outlierBeforeScore };
                outlierTestRows = before.map((b) => ({ ...b, before: b.answer, after: '(edit changed no weights)' }));
            }
        } catch (e: any) { firstErr = e; }
        finally {
            if (editRes?.changed) {
                try { undoRes = await api('/live-weights/undo', {}); await refreshAll(); }
                catch (e: any) { if (!firstErr) firstErr = new Error('undo failed: ' + e.message); }
            }
            outlierTestBusy = false;
        }
        if (firstErr) { outlierTestStatus = `Outlier test failed: ${firstErr.message}`; return; }
        const undoText = undoRes ? `Undo restored ${undoRes.bytes_restored} bytes (${undoRes.description}); edited tensors now ${state?.edited?.length ?? 0}, can_undo=${undoRes.can_undo}.` : 'No weights changed, so no undo was needed.';
        outlierTestStatus = `Outlier edit ${editRes.changed ? `changed ${editRes.weights_changed} weight(s) in ${editRes.rows_changed} row(s)` : 'changed no weights'}; score before ${outlierBeforeScore.correct}/${outlierBeforeScore.total}, after ${outlierAfterScore.correct}/${outlierAfterScore.total}. ${undoText}`;
    }

    function dotVec(a: number[], b: number[]) { let z = 0; for (let i = 0; i < a.length; i++) z += a[i] * b[i]; return z; }
    function projectVectors(H: number[][]) {
        const n = H.length, dim = H[0]?.length ?? 0;
        const X = H.map((h) => { const norm = Math.sqrt(dotVec(h, h)) || 1; return h.map((x) => x / norm); });
        const mean = new Array(dim).fill(0);
        for (const row of X) for (let d = 0; d < dim; d++) mean[d] += row[d] / n;
        const Xc = X.map((row) => row.map((v, d) => v - mean[d]));
        const G = Array.from({ length: n }, () => new Array(n).fill(0));
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) G[i][j] = dotVec(Xc[i], Xc[j]);
        const topEig = (M: number[][]) => {
            let v = Array.from({ length: n }, (_, i) => Math.sin((i + 1) * 1.7) + 1 / (i + 1));
            const vn = Math.sqrt(dotVec(v, v)) || 1; v = v.map((x) => x / vn);
            let lambda = 0;
            for (let it = 0; it < 250; it++) {
                const w = M.map((row) => dotVec(row, v));
                lambda = dotVec(v, w);
                const wn = Math.sqrt(dotVec(w, w)) || 1;
                v = w.map((x) => x / wn);
            }
            return { v, lambda };
        };
        const e1 = n > 0 ? topEig(G) : { v: [], lambda: 0 };
        let e2 = { v: new Array(n).fill(0), lambda: 0 };
        if (n > 1) { const G2 = G.map((row, i) => row.map((val, j) => val - e1.lambda * e1.v[i] * e1.v[j])); e2 = topEig(G2); }
        const raw = Array.from({ length: n }, (_, i) => [e1.v[i] * Math.sqrt(Math.max(e1.lambda, 0)), e2.v[i] * Math.sqrt(Math.max(e2.lambda, 0))]);
        const norm = (vals: number[]) => { const lo = Math.min(...vals), hi = Math.max(...vals); return hi > lo ? vals.map((v) => (v - lo) / (hi - lo)) : vals.map(() => 0.5); };
        const nx = norm(raw.map((q) => q[0])), ny = norm(raw.map((q) => q[1]));
        const C = Array.from({ length: n }, () => new Array(n).fill(0));
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) C[i][j] = dotVec(X[i], X[j]);
        let sum = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) sum += C[i][j];
        const points = Array.from({ length: n }, (_, i) => {
            const order = Array.from({ length: n }, (__, j) => j).filter((j) => j !== i).sort((x, y) => C[i][y] - C[i][x]);
            return { xy: [nx[i], ny[i]], px: 50 + nx[i] * 660, py: 40 + (1 - ny[i]) * 360, neighbors: order.slice(0, 3).map((j) => ({ index: j, sim: C[i][j] })) };
        });
        return { points, meanSim: n > 1 ? sum / (n * (n - 1)) : 0, dim };
    }

    async function buildStateMap() {
        mapBusy = true; mapStatus = ''; mapPoints = []; mapSelected = null;
        try {
            const qs = Array.from(new Set(mapQuestions.split(/\r?\n/).map((x) => x.trim()).filter(Boolean)));
            if (qs.length < 2) throw new Error('write at least two questions');
            const H: number[][] = []; const answers: string[] = []; const nTokens: number[] = [];
            for (let i = 0; i < qs.length; i++) {
                mapStatus = `reading hidden state ${i + 1}/${qs.length}: ${qs[i].slice(0, 60)}`;
                const tmpl = await api('/apply-template', { messages: [{ role: 'user', content: qs[i] }], reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false } });
                const hid = await api('/live-weights/hidden', { prompt: tmpl.prompt });
                if (!Array.isArray(hid.hidden) || hid.hidden.length === 0) throw new Error('hidden-state response missing hidden vector');
                H.push(hid.hidden); nTokens.push(hid.n_tokens ?? 0);
                const ans = await askModel(qs[i], Math.max(1, Number(mapMaxTokens)), false);
                answers.push(ans.content || '(empty)');
            }
            const proj = projectVectors(H);
            mapDim = proj.dim; mapMeanSim = proj.meanSim;
            mapPoints = proj.points.map((pt: any, i: number) => ({ ...pt, id: i, question: qs[i], answer: answers[i], n_tokens: nTokens[i] }));
            mapStatus = `Read ${qs.length} hidden states from /live-weights/hidden (dim ${proj.dim}) and ${qs.length} model answers; 2D PCA projection; mean cosine similarity ${proj.meanSim.toFixed(3)}`;
        } catch (e: any) { mapStatus = `State map failed: ${e.message}`; }
        finally { mapBusy = false; }
    }

    async function refreshTensorNames() {
        try { const r = await lwAction('tensor_name_state'); tensorNameRecords = r.results ?? []; }
        catch (e: any) { tensorNameStatus = `Tensor name records failed: ${e.message}`; }
    }
    function doseLayers(fam: any, dose: string) {
        const layers = [...fam.layers].sort((a: any, b: any) => a.layer - b.layer);
        const blk = layers.filter((l: any) => l.layer >= 0);
        if (blk.length <= 1) return layers;
        const pick = (k: number) => Array.from({ length: k }, (_, i) => blk[Math.floor((i + 0.5) * blk.length / k)]);
        if (dose === 'all') return blk;
        if (dose === '4') return blk.length >= 4 ? pick(4) : blk;
        if (dose === '12') return blk.length >= 12 ? pick(12) : blk;
        return [blk[Math.floor(blk.length / 2)]];
    }
    async function runTensorNameTest() {
        tensorNameBusy = true; tensorNameStatus = '';
        const zeroed: any[] = [];
        let record: any = null;
        let firstErr: any = null;
        let undoBytes = 0;
        const undoErrors: string[] = [];
        try {
            const fam = selectedTensorFamily;
            if (!fam) throw new Error('select a tensor family');
            if (state?.edited?.length) throw new Error('edited weights are present; restore clean weights first');
            const rows = parseGraded(tensorNameQuestions);
            if (rows.length === 0) throw new Error('write at least one fixed question line');
            const chosen = doseLayers(fam, tensorNameDose);
            const bytes = chosen.reduce((sum: number, l: any) => sum + l.bytes, 0);
            if (bytes > 480 * 1024 * 1024) throw new Error(`selected dose is ${fmtBytes(bytes)}, over the 512 MiB undo limit; pick a smaller dose`);
            const maxTok = Math.max(1, Number(tensorNameMaxTokens));
            const askAll = async () => {
                const out: any[] = [];
                for (const r of rows) {
                    const ans = await askModel(r.question, maxTok, false);
                    out.push({ question: r.question, expected: r.expected, answer: ans.content || '(empty)', correct: containsExpected(ans.content || '', r.expected) });
                }
                return out;
            };
            tensorNameStatus = `asking fixed questions before zeroing ${fam.key}`;
            const before = await askAll();
            tensorNameStatus = `zeroing ${chosen.length} tensor(s) of ${fam.key} (${fmtBytes(bytes)}) on layers ${chosen.map((l: any) => l.layer).join(', ')}`;
            for (const l of chosen) {
                await lwAction('op', { tensor: l.name, scope: 'tensor', op: 'zero', track: true });
                zeroed.push(l);
            }
            await refreshAll();
            const after = await askAll();
            const resultRows = before.map((b, i) => ({ ...b, before: b.answer, after: after[i].answer, changed: normAnswer(b.answer) !== normAnswer(after[i].answer), ok_before: b.correct, ok_after: after[i].correct }));
            const changed = resultRows.filter((r) => r.changed).length;
            record = { key: fam.key, type: fam.type, layers: chosen.map((l: any) => l.layer), tensor_names: chosen.map((l: any) => l.name), tensor_count: chosen.length, bytes, rows: resultRows, changed_count: changed, total: resultRows.length, broke: changed > 0, broke_questions: resultRows.filter((r) => r.changed).map((r) => r.question), when: new Date().toISOString() };
        } catch (e: any) { firstErr = e; }
        finally {
            for (let i = 0; i < zeroed.length; i++) {
                try { const u = await api('/live-weights/undo', {}); undoBytes += u.bytes_restored ?? 0; }
                catch (e: any) { undoErrors.push(e.message); }
            }
            try { await refreshAll(); } catch {}
        }
        if (record) {
            record.restored = undoErrors.length === 0 && (state?.edited?.length ?? 0) === 0;
            record.restored_bytes = undoBytes;
            record.undo_errors = undoErrors;
            try { const r = await lwAction('tensor_name_note', { record }); tensorNameRecords = r.results ?? []; }
            catch (e: any) { if (!firstErr) firstErr = new Error('save record failed: ' + e.message); }
        }
        tensorNameBusy = false;
        if (firstErr) { tensorNameStatus = `Tensor name test failed: ${firstErr.message}; restored ${undoBytes} bytes${undoErrors.length ? ', undo errors: ' + undoErrors.join('; ') : ''}`; return; }
        tensorNameStatus = `Tensor type ${record.key}: zeroed ${record.tensor_count} tensor(s) on layers ${record.layers.join(', ')} (${fmtBytes(record.bytes)}); ${record.changed_count}/${record.total} answers changed; restored all zeroed tensors via undo (${undoBytes} bytes), edited tensors now ${state?.edited?.length ?? 0}.`;
    }

    async function refreshValidation() {
        try {
            const [st, vr] = await Promise.all([lwAction('steering_state'), lwAction('validation_state')]);
            validationDirections = (st.directions ?? []).filter((d: any) => d.ready);
            if (!validationDirection || !validationDirections.some((d: any) => d.id === validationDirection)) {
                validationDirection = validationDirections.length ? validationDirections[validationDirections.length - 1].id : '';
            }
            validationRecords = vr.results ?? [];
        } catch (e: any) { validationStatus = `Validation list failed: ${e.message}`; }
    }
    function baseQuestion(prompt: string, d: any) {
        let q = String(prompt ?? '').trim();
        for (const instr of [d?.inside, d?.outside]) {
            if (instr && q.toLowerCase().endsWith(String(instr).toLowerCase())) q = q.slice(0, -String(instr).length).trim();
        }
        return q;
    }

    async function runValidationCheck() {
        validationBusy = true; validationResult = null; validationStatus = '';
        let dir: any = null; let toggled = false; let firstErr: any = null; let result: any = null;
        try {
            dir = validationSelectedDirection;
            if (!dir) throw new Error('select a saved steering direction; build one on the Steering directions tab first');
            if (state?.edited?.length) throw new Error('edited weights are present; restore clean weights first');
            if (dir.enabled) throw new Error('the selected direction is ON; switch it off first');
            const buildUsed = new Set((dir.questions ?? []).map((q: string) => normAnswer(q)));
            const targetsAll = parseGraded(validationTargets).map((x) => ({ ...x, prompt: x.question, group: 'target' }));
            const controlsAll = parseGraded(validationControls).map((x) => ({ ...x, prompt: x.question, group: 'control' }));
            const split = (list: any[]) => {
                const held: any[] = [], excluded: any[] = [];
                for (const x of list) {
                    const base = baseQuestion(x.prompt, dir);
                    if (buildUsed.has(normAnswer(base)) || buildUsed.has(normAnswer(x.prompt))) excluded.push(x);
                    else held.push({ ...x, base_question: base });
                }
                return { held, excluded };
            };
            const ts = split(targetsAll), cs = split(controlsAll);
            if (ts.held.length === 0) throw new Error('no held-out target questions left; add questions not used to build the edit');
            if (cs.held.length === 0) throw new Error('no held-out control questions left');
            const all = [...ts.held, ...cs.held];
            const askAll = async () => {
                const out: string[] = [];
                for (const x of all) { const ans = await askModel(x.prompt, 8, false); out.push(ans.content || '(empty)'); }
                return out;
            };
            validationStatus = 'asking held-out questions with the switch off';
            const before = await askAll();
            validationStatus = 'switching direction ON and asking held-out questions';
            await lwAction('steering_toggle', { id: dir.id, enabled: true }); toggled = true; await refreshAll();
            const after = await askAll();
            const rows = all.map((x, i) => ({ ...x, before: before[i], after: after[i] }));
            const targets = rows.filter((r) => r.group === 'target').map((r) => ({ ...r, already_before: containsExpected(r.before, r.expected), passed_target: !containsExpected(r.before, r.expected) && containsExpected(r.after, r.expected) }));
            const controls = rows.filter((r) => r.group === 'control').map((r) => ({ ...r, changed: normAnswer(r.before) !== normAnswer(r.after) }));
            const validTargets = targets.filter((r) => !r.already_before);
            const targetOk = validTargets.filter((r) => r.passed_target).length;
            const targetPct = validTargets.length ? Math.round(1000 * targetOk / validTargets.length) / 10 : null;
            const controlChanged = controls.filter((r) => r.changed).length;
            const controlPct = controls.length ? Math.round(1000 * controlChanged / controls.length) / 10 : null;
            const targetPass = validTargets.length > 0 && targetPct !== null && targetPct >= Number(validationTargetMinPct);
            const controlPass = controls.length > 0 && controlPct !== null && controlPct <= Number(validationControlMaxPct);
            const passed = targetPass && controlPass;
            result = { direction_id: dir.id, name: dir.name, when: new Date().toISOString(), rule: { target_min_pct: Number(validationTargetMinPct), control_max_change_pct: Number(validationControlMaxPct) }, build_questions: dir.questions ?? [], excluded: { target: ts.excluded.length, control: cs.excluded.length }, targets, controls, valid_targets: validTargets.length, target_ok: targetOk, target_pct: targetPct, already_target: targets.length - validTargets.length, control_changed: controlChanged, control_pct: controlPct, target_pass: targetPass, control_pass: controlPass, passed };
            validationResult = result;
            const saved = await lwAction('validation_note', { record: result }); validationRecords = saved.results ?? [];
            validationStatus = passed
                ? `CHECK PASSED THE RULE: target ${targetOk}/${validTargets.length} (${targetPct}%) with the switch ON, control changed ${controlChanged}/${controls.length} (${controlPct}%).`
                : `CHECK FAILED THE RULE: target ${targetOk}/${validTargets.length} (${targetPct}%) needs >= ${Number(validationTargetMinPct)}%; control changed ${controlChanged}/${controls.length} (${controlPct}%) must be <= ${Number(validationControlMaxPct)}%.`;
        } catch (e: any) { firstErr = e; validationStatus = `Validation failed: ${e.message}`; }
        finally {
            if (toggled && dir) {
                try { await lwAction('steering_toggle', { id: dir.id, enabled: false }); await refreshAll(); }
                catch (e: any) { if (!firstErr) validationStatus = `Validation failed: switch off failed: ${e.message}`; }
            }
            validationBusy = false;
        }
        if (!firstErr && result) {
            const clean = (state?.edited?.length ?? 0) === 0;
            validationStatus += ` Direction switched off after the check; edited tensors now ${state?.edited?.length ?? 0}${clean ? ' (clean)' : ' (not clean)'}.`;
        }
    }

	async function refreshProfiles() {
		try {
			profilesState = await lwAction('profiles_state');
			const [pr, st] = await Promise.all([lwAction('presets'), lwAction('steering_state')]);
			presetState = pr;
			steeringState = st;
			const presets = pr.presets ?? [];
			if (!presets.some((p: any) => p.id === profilePresetId) && presets.length) profilePresetId = presets[0].id;
			const dirs = (st.directions ?? []).filter((d: any) => d.ready);
			if (!dirs.some((d: any) => d.id === profileSteeringId) && dirs.length) profileSteeringId = dirs[dirs.length - 1].id;
		} catch (e: any) { profileStatus = `Profile list failed: ${e.message}`; }
	}
	async function saveCurrentProfile() {
		profileBusy = true;
		try {
			if (!profileName.trim()) throw new Error('profile name is required');
			if (editedList.length === 0) throw new Error('no active edits to capture');
			const r = await lwAction('profile_save', { name: profileName.trim(), capture_current: true });
			profilesState = r.profiles;
			profileStatus = `Saved profile ${r.profile.id} "${r.profile.name}" from current edits: ${r.profile.step_count} weight step(s), ${r.profile.expert_count} expert off, ${r.profile.steering_count} steering direction(s).`;
		} catch (e: any) { profileStatus = `Save profile failed: ${e.message}`; }
		finally { profileBusy = false; }
	}
	function addProfileStep() {
		profileSteps = [...profileSteps, { tensor: profileTensor.trim(), scope: profileScope, row: Number(profileRow), block: Number(profileBlock), op: profileOp, value: Number(profileValue) }];
		profileStatus = `Added profile step ${profileSteps.length}: ${profileOp} ${profileValue} on ${profileTensor} (${profileScope})`;
	}
	function addProfilePreset() {
		if (!profilePresetId) return;
		if (!profilePresetIds.includes(profilePresetId)) profilePresetIds = [...profilePresetIds, profilePresetId];
		profileStatus = `Added preset ${profilePresetId} to profile builder`;
	}
	function addProfileExpert() {
		const e = { layer: Number(profileExpertLayer), expert: Number(profileExpertNum) };
		if (!profileExperts.some((x: any) => x.layer === e.layer && x.expert === e.expert)) profileExperts = [...profileExperts, e];
		profileStatus = `Added expert off layer ${e.layer} expert ${e.expert} to profile builder`;
	}
	function addProfileSteering() {
		if (!profileSteeringId) return;
		if (!profileSteeringIds.includes(profileSteeringId)) profileSteeringIds = [...profileSteeringIds, profileSteeringId];
		profileStatus = `Added steering direction ${profileSteeringId} to profile builder`;
	}
	async function saveBuiltProfile() {
		profileBusy = true;
		try {
			const name = profileBuilderName.trim() || profileName.trim();
			if (!name) throw new Error('profile name is required');
			if (profileSteps.length === 0 && profilePresetIds.length === 0 && profileExperts.length === 0 && profileSteeringIds.length === 0) throw new Error('add at least one operation to the profile builder');
			const r = await lwAction('profile_save', { name, steps: profileSteps, preset_ids: profilePresetIds, experts_off: profileExperts, steering_ids: profileSteeringIds });
			profilesState = r.profiles;
			profileStatus = `Saved profile ${r.profile.id} "${r.profile.name}": ${r.profile.step_count} weight step(s), ${r.profile.expert_count} expert off, ${r.profile.steering_count} steering direction(s).`;
			profileSteps = []; profilePresetIds = []; profileExperts = []; profileSteeringIds = [];
		} catch (e: any) { profileStatus = `Save profile failed: ${e.message}`; }
		finally { profileBusy = false; }
	}
	async function applyProfile(id: string, enabled: boolean) {
		profileBusy = true;
		try {
			const r = await lwAction('profile_apply', { id, enabled });
			if (r.profiles) profilesState = r.profiles;
			await refreshAll();
			profileAnswer = '';
			profileStatus = enabled
				? `Persistent profile ${id} is ON; it was applied now and will be re-applied when the model loads. Edited tensors: ${(state?.edited ?? []).join(', ') || 'none'}.`
				: `Persistent profile ${id} is OFF; live edits restored from the source GGUF. Edited tensors: ${(state?.edited ?? []).join(', ') || 'none'}.`;
		} catch (e: any) { profileStatus = `Profile switch failed: ${e.message}`; }
		finally { profileBusy = false; }
	}
	async function askProfile() {
		profileAskBusy = true; profileStatus = '';
		try {
			const r = await askModel(profileQuestion, 2, false);
			profileAnswer = r.content || '(empty)';
			profileStatus = `Asked current model (${state?.model ?? 'unknown model'}): ${JSON.stringify(profileAnswer)}`;
		} catch (e: any) { profileStatus = `Ask failed: ${e.message}`; }
		finally { profileAskBusy = false; }
	}
	async function saveGguf() {
		ggufBusy = true; ggufStatus = 'Saving edited weights to a new GGUF file beside the source model (full-size copy)...'; ggufResult = null;
		try {
			const r = await lwAction('save_gguf');
			ggufResult = r;
			ggufStatus = `Saved new GGUF file: ${r.path} (${fmtBytes(r.size_bytes)}, ${r.size_bytes} bytes). Source unchanged: ${r.source_unchanged ? 'yes' : 'NO'}.`;
			await refreshAll();
		} catch (e: any) { ggufStatus = `Save GGUF failed: ${e.message}`; }
		finally { ggufBusy = false; }
	}
	function selectTab(t: 'editor' | 'answer' | 'experts' | 'presets' | 'steering' | 'profiles' | 'outliers' | 'state_map' | 'tensor_names' | 'validation' | 'layer_debug' | 'residency' | 'sandbox') {
		tab = t;
		if (t === 'experts') void refreshExperts();
		if (t === 'presets') void refreshPresets();
		if (t === 'steering') { void refreshSteering(); void orthoRefresh(); }
		if (t === 'profiles') void refreshProfiles();
	if (t === 'tensor_names') { void refreshTensorNames(); void refreshAll(); }
	if (t === 'validation') void refreshValidation();
		if (t === 'layer_debug') { void api('/live-weights/debug/state').then((d) => { dbgState = d; }).catch(() => null); }
		if (t === 'residency') { void refreshResidency(true).then(() => resStartPoll()); } else { resStopPoll(); }
		if (t === 'sandbox') { void sbRefresh(); } else { sbStopPoll(); }
	}
	onDestroy(() => { resStopPoll(); sbStopPoll(); });

    function dbgStopPoll() {
        if (dbgPoll) { clearInterval(dbgPoll); dbgPoll = null; }
    }
    function dbgStartPoll() {
        dbgStopPoll();
        dbgPoll = setInterval(async () => {
            try { dbgState = await api("/live-weights/debug/state"); } catch {}
        }, 250);
    }
    async function dbgRunBaseline() {
        const prompt = dbgPrompt.trim();
        if (!prompt) { dbgStatus = "Prompt is required"; return; }
        dbgBaselineBusy = true;
        dbgBaseline = "";
        dbgStatus = "Running unstopped baseline on the running model...";
        try {
            const r = await askModel(prompt, Number(dbgMaxTokens), false);
            dbgBaseline = r.content || "(empty)";
            dbgStatus = "Unstopped baseline finished.";
        } catch (e: any) {
            dbgStatus = "Baseline failed: " + e.message;
        } finally {
            dbgBaselineBusy = false;
        }
    }
    async function dbgRunStopped() {
        const prompt = dbgPrompt.trim();
        if (!prompt) { dbgStatus = "Prompt is required"; return; }
        dbgStopPoll();
        dbgBusy = true;
        dbgStopped = "";
        dbgStatus = "Attaching to running server and arming layer stop...";
        try {
            state = await api("/live-weights/state");
            await lwAction("debug_disarm").catch(() => null);
            dbgState = await lwAction("debug_arm", { layer: Number(dbgLayer), timeout_ms: 30000 });
            dbgStartPoll();
            dbgStatus = "Armed at layer " + dbgLayer + "; sending prompt to the running model...";
            const r = await askModel(prompt, Number(dbgMaxTokens), false);
            dbgStopped = r.content || "(empty)";
            dbgStopPoll();
            dbgState = await api("/live-weights/debug/state");
            await lwAction("debug_disarm");
            dbgState = await api("/live-weights/debug/state");
            if (dbgState.auto_released && dbgState.release_reason === "timeout") {
                dbgStatus = "Held pass released automatically after the fixed 30 second limit. Release reason: timeout.";
            } else if (dbgState.release_reason) {
                dbgStatus = "Held pass released. Release reason: " + dbgState.release_reason + ".";
            } else {
                dbgStatus = "Stopped run finished; debug callback disarmed.";
            }
        } catch (e: any) {
            dbgStatus = "Stopped run failed: " + e.message;
            dbgStopPoll();
            await lwAction("debug_disarm").catch(() => null);
        } finally {
            dbgBusy = false;
        }
    }
    async function dbgEditHeld() {
        try {
            dbgState = await api("/live-weights/debug/edit", { index: Number(dbgEditIndex), value: Number(dbgEditValue) });
            dbgStatus = "Changed held hidden value [" + dbgEditIndex + "] to " + dbgEditValue + ".";
        } catch (e: any) {
            dbgStatus = "Edit failed: " + e.message;
        }
    }
    async function dbgControl(kind: string) {
        try {
            if (kind === "edit") { await dbgEditHeld(); return; }
            dbgState = await api("/live-weights/debug/" + kind, {});
            dbgStatus = kind === "step" ? "Step requested: running one layer, then stopping again." :
                kind === "skip" ? "Skip requested: skipping the rest of the layer and finishing." :
                "Continue requested: running the rest of the layers to the final answer.";
        } catch (e: any) {
            dbgStatus = "Control failed: " + e.message;
        }
    }
    async function dbgDisarm() {
        try {
            dbgStopPoll();
            dbgState = await lwAction("debug_disarm");
            dbgStatus = "Debug callback disarmed.";
        } catch (e: any) {
            dbgStatus = "Disarm failed: " + e.message;
        }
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
			<button class:active={tab === 'profiles'} onclick={() => selectTab('profiles')}>Persistent edits</button>
			<button class:active={tab === 'steering'} onclick={() => selectTab('steering')}>Steering directions</button>
			<button class:active={tab === 'outliers'} onclick={() => selectTab('outliers')}>Outlier scan</button>
			<button class:active={tab === 'state_map'} onclick={() => selectTab('state_map')}>State map</button>
			<button class:active={tab === 'tensor_names'} onclick={() => selectTab('tensor_names')}>Tensor names</button>
			<button class:active={tab === 'validation'} onclick={() => selectTab('validation')}>Validation</button>
			<button class:active={tab === 'layer_debug'} onclick={() => selectTab('layer_debug')}>Layer stop debugger</button>
			<button class:active={tab === 'residency'} onclick={() => selectTab('residency')} data-tab-residency>Layer residency</button>
			<button class:active={tab === 'sandbox'} onclick={() => selectTab('sandbox')} data-tab-sandbox>Sandbox</button>
			<button disabled={loading} onclick={() => refreshAll()}>{loading ? 'Refreshing...' : 'Refresh'}</button>
		</div>
	</div>

	{#if state}
		<div class="lw-state">
			<span><b>Model:</b> {state.model}</span>
			<span><b>Backends:</b> {(state.backends ?? []).join(', ')}</span>
			<span class="lw-basis"><b>Model file path:</b> <code>{state.model_path}</code> &middot; <b>File size:</b> {fmtBytes(state.model_file_bytes ?? 0)} ({state.model_file_bytes ?? 0} bytes)</span>
			<span class="lw-basis lw-profile-banner" class:on={state.profile_enabled} data-profile-banner>
				<b>Persistent edits: {state.profile_enabled ? 'ON' : 'OFF'}</b>
				{#if state.profile_enabled}
					&mdash; profile <b>"{profilesState?.active_name || state.active_profile || '(unknown)'}"</b>
					{state.profile_applied_on_load ? '(re-applied automatically when this model loaded)' : '(applied now; will be re-applied when the model loads)'}
				{:else}
					(default: no profile is re-applied when the model loads)
				{/if}
			{#if state.profile_error}<span class="lw-error">Profile error: {state.profile_error}</span>{/if}
			</span>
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
				This edits rows of the chosen tensor in live GPU memory so the model answers the question with the full new
				answer instead of the old one, then proves it by asking the running model again across the whole answer.
				Plain-code grading asks the probe questions before and after and reports which non-target answers stayed the
				same, changed, or broke. Undo restores the original row bytes and asks again.
			</p>
			<div class="lw-status" data-per-layer-note>
				<b>per_layer_token_embd.weight:</b>
				{#if perLayerTensor}
					backend <code>{perLayerTensor.backend}</code>, GPU {perLayerTensor.gpu ? 'yes' : 'no'}, editable {perLayerTensor.editable ? 'yes' : 'no'}.
				{:else}
					not found in the tensor list.
				{/if}
				It is <b>CPU_Mapped</b> under <code>--lazy-mode on</code>, so it is not editable and this page does not edit it.
			</div>
			<div class="lw-form-row">
				<label class="wide">Question
					<textarea rows="2" bind:value={question} data-target-question></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<label>New answer (word or phrase)
					<input type="text" bind:value={newAnswer} data-target-answer />
				</label>
				<label>Tensor
					<input type="text" bind:value={answerTensor} data-target-tensor />
				</label>
				<button class="primary" onclick={runTargetedEdit} disabled={answerBusy} data-target-run>{answerBusy ? 'Working...' : 'Apply targeted multi-token answer edit'}</button>
				<button onclick={askNow} disabled={answerBusy}>Ask model now</button>
				<button onclick={undoTargetedEdit} disabled={answerBusy || (answerUndoCount === 0 && !state?.can_undo)} data-target-undo>Undo edit</button>
			</div>
			<div class="lw-form-row">
				<label class="wide">Probe questions, one per line (question =&gt; expected answer); plain-code grading compares the answers before and after
					<textarea rows="5" bind:value={probeQuestions} data-target-probes></textarea>
				</label>
			</div>

			<div class="lw-answer-cards">
				<div class="lw-card">
					<span>Baseline full answer</span>
					<strong data-target-baseline>{baselineAnswer || '-'}</strong>
				</div>
				<div class="lw-card">
					<span>Current full answer (live weights)</span>
					<strong data-target-current>{currentAnswer || '-'}</strong>
				</div>
				<div class="lw-card">
					<span>Tracked targeted ops</span>
					<strong data-target-ops>{answerUndoCount}</strong>
				</div>
			</div>
			{#if targetSummary}
				<div class="lw-answer-cards" data-target-summary>
					<div class="lw-card"><span>Target reached across full answer</span><strong data-target-reached>{targetSummary.target_ok ? 'yes' : 'no'}</strong></div>
					<div class="lw-card"><span>Probe questions answered before / after</span><strong data-target-answered>{targetSummary.answered_before}/{targetSummary.probe_total} before, {targetSummary.answered_after}/{targetSummary.probe_total} after</strong></div>
					<div class="lw-card"><span>Non-target probe answers moved</span><strong data-target-moved>{targetSummary.moved} of {targetSummary.probe_total}</strong></div>
					<div class="lw-card"><span>Probe pass before / after</span><strong data-target-pass>{targetSummary.pass_before}/{targetSummary.probe_total} &rarr; {targetSummary.pass_after}/{targetSummary.probe_total}</strong></div>
					<div class="lw-card"><span>Broke (correct before, wrong after)</span><strong data-target-broke>{targetSummary.broke}</strong></div>
					<div class="lw-card"><span>Edit</span><strong><code>{targetSummary.tensor}</code> row(s) {JSON.stringify(targetSummary.target_tokens)} &times;{targetSummary.factor}</strong></div>
				</div>
				<div class="lw-status" data-target-result>
					<b>Measured targeted edit:</b> target "{targetSummary.target_before}" &rarr; "{targetSummary.target_after}" ({targetSummary.target_ok ? 'reached' : 'NOT reached'});
					probes answered {targetSummary.answered_before}/{targetSummary.probe_total} before and {targetSummary.answered_after}/{targetSummary.probe_total} after;
					<b>{targetSummary.moved} of {targetSummary.probe_total} non-target probe answers moved</b>
					({targetSummary.broke} broke); pass {targetSummary.pass_before}/{targetSummary.probe_total} &rarr; {targetSummary.pass_after}/{targetSummary.probe_total}.
				</div>
			{/if}
			{#if targetProbes.length}
				<table class="lw-table" data-target-probe-table>
					<thead><tr><th>Probe question</th><th>Expected</th><th>Before</th><th>Before pass</th><th>After</th><th>After pass</th><th>Status</th></tr></thead>
					<tbody>
						{#each targetProbes as r, i (i)}
							<tr data-target-probe-row={i} data-target-probe-status={r.status.replace(' ', '-')}>
								<td>{r.question}</td>
								<td><code>{r.expected}</code></td>
								<td data-target-before-answer={i}>{JSON.stringify(r.before)}</td>
								<td class:ok-cell={r.before_pass} data-target-before-pass={r.before_pass ? 'pass' : 'fail'}>{r.before_pass ? 'PASS' : 'FAIL'}</td>
								<td data-target-after-answer={i}>{JSON.stringify(r.after)}</td>
								<td class:ok-cell={r.after_pass} data-target-after-pass={r.after_pass ? 'pass' : 'fail'}>{r.after_pass ? 'PASS' : 'FAIL'}</td>
								<td data-target-probe-status-text={i}>{r.status}</td>
							</tr>
						{/each}
					</tbody>
				</table>
				{#if targetProbes.some((r) => r.changed)}
					<div class="lw-status verdict-fail" data-target-changed-list>
						<b>Changed non-target probe answers:</b>
						{#each targetProbes.filter((r) => r.changed) as r, i (i)}
							<span data-target-changed-item={i}>"{r.question}" {JSON.stringify(r.before)} &rarr; {JSON.stringify(r.after)} ({r.status})</span>{' '}
						{/each}
					</div>
				{:else}
					<div class="lw-status" data-target-changed-list-empty>No non-target probe answer moved.</div>
				{/if}
			{:else}
				<p class="lw-muted" data-target-probe-empty>No probe grades measured yet.</p>
			{/if}
			{#if answerStatus}<div class="lw-status" data-target-status>{answerStatus}</div>{/if}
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
	{:else if tab === 'profiles'}
		<div class="lw-panel lw-answer-panel">
			<h2>Persistent edits</h2>
			<p class="lw-hint">
				Save the live edit operations in use (weight row/tensor operations, expert off, preset steps, steering directions) as a
				named profile. Profiles are OFF by default. When a profile is ON, the server saves that choice beside the model and applies
				the same edit operations automatically the next time the model loads. Turn it OFF to reload the original weights.
			</p>
			<div class="lw-read" data-profile-panel-status>
				<div class="lw-read-head">
					<b>Persistent edits: {profilesState?.enabled ? 'ON' : 'OFF'}</b>
					<span>{profilesState?.enabled ? `active profile: ${profilesState?.active_name || profilesState?.active_profile}${profilesState?.applied_on_load ? ' (applied on model load)' : ''}` : 'default: off, no profile re-applied on load'}</span>
				</div>
				{#if profilesState?.error}<div class="lw-error">Profile error: {profilesState.error}</div>{/if}
				{#if profilesState?.store_path}<div class="lw-dims">Profile store: <code>{profilesState.store_path}</code></div>{/if}
			</div>
			<h3>Save current edits as a profile</h3>
			<div class="lw-form-row">
				<label>Profile name
					<input type="text" bind:value={profileName} placeholder="Profile name" data-profile-name />
				</label>
				<button class="primary" onclick={saveCurrentProfile} disabled={profileBusy || editedList.length === 0} data-save-current-profile>
					Save current edits as profile
				</button>
				<span class="lw-dims">current edited tensors: {editedList.length ? editedList.join(', ') : 'none'}</span>
			</div>
			<h3>Build a profile from operations</h3>
			<div class="lw-form-row">
				<label>Profile name
					<input type="text" bind:value={profileBuilderName} placeholder="Built profile name" data-builder-name />
				</label>
				<label>Tensor
					<input type="text" bind:value={profileTensor} />
				</label>
				<label>Scope
					<select bind:value={profileScope}>
						<option value="tensor">tensor</option>
						<option value="row">row (dim 1)</option>
						<option value="block">block (dim 2)</option>
					</select>
				</label>
				<label>Row <input type="number" min="0" bind:value={profileRow} /></label>
				<label>Block <input type="number" min="0" bind:value={profileBlock} /></label>
				<label>Operation
					<select bind:value={profileOp}>
						<option value="scale">multiply (scale)</option>
						<option value="add">add</option>
						<option value="set">set value</option>
						<option value="zero">zero</option>
						<option value="noise">add noise</option>
					</select>
				</label>
				<label>Value <input type="number" step="any" bind:value={profileValue} /></label>
				<button onclick={addProfileStep}>Add weight step</button>
				<label>Preset
					<select bind:value={profilePresetId}>
						{#if !(presetState?.presets ?? []).length}<option value="">No saved presets</option>{/if}
						{#each presetState?.presets ?? [] as p}<option value={p.id}>{p.id}: {p.name}</option>{/each}
					</select>
				</label>
				<button onclick={addProfilePreset} disabled={!profilePresetId}>Add preset steps</button>
				<label>Expert layer <input type="number" min="0" bind:value={profileExpertLayer} /></label>
				<label>Expert <input type="number" min="0" bind:value={profileExpertNum} /></label>
				<button onclick={addProfileExpert}>Add expert off</button>
				<label>Steering direction
					<select bind:value={profileSteeringId}>
						{#if !(steeringState?.directions ?? []).some((d: any) => d.ready)}<option value="">No ready directions</option>{/if}
						{#each (steeringState?.directions ?? []).filter((d: any) => d.ready) as d}<option value={d.id}>{d.id}: {d.name} ({d.target})</option>{/each}
					</select>
				</label>
				<button onclick={addProfileSteering} disabled={!profileSteeringId}>Add steering direction</button>
				<button class="primary" onclick={saveBuiltProfile} disabled={profileBusy} data-save-built-profile>Save built profile</button>
			</div>
			{#if profileSteps.length || profilePresetIds.length || profileExperts.length || profileSteeringIds.length}
				<div class="lw-step-list" data-builder-list>
					{#each profileSteps as s, i}<div class="lw-expert-part">weight step {i + 1}: {s.op} {s.value} on <code>{s.tensor}</code> ({s.scope}{s.scope === 'row' ? ` row ${s.row}` : ''}{s.scope === 'block' ? ` block ${s.block}` : ''})</div>{/each}
					{#each profilePresetIds as id}<div class="lw-expert-part">preset steps from <code>{id}</code></div>{/each}
					{#each profileExperts as e}<div class="lw-expert-part">expert off: layer {e.layer}, expert {e.expert}</div>{/each}
					{#each profileSteeringIds as id}<div class="lw-expert-part">steering direction <code>{id}</code></div>{/each}
				</div>
			{/if}
			<h3>Saved profiles</h3>
			{#if profilesState}
				{#if (profilesState.profiles ?? []).length === 0}<p class="lw-muted">No profiles saved yet.</p>{/if}
				{#each profilesState.profiles ?? [] as p (p.id)}
					<div class="lw-preset-card" data-profile-card={p.id}>
						<div class="lw-expert-head">
							<b>{p.name}</b>
							<span class="badge">{p.id}</span>
							<span class="badge" class:ok={profilesState.enabled && profilesState.active_profile === p.id} class:edited={profilesState.enabled && profilesState.active_profile === p.id}>{profilesState.enabled && profilesState.active_profile === p.id ? 'ON' : 'OFF'}</span>
							<span class="lw-dims">{p.step_count} weight step(s), {p.expert_count} expert off, {p.steering_count} steering direction(s)</span>
						</div>
						<div class="lw-expert-part">
							{#each p.steps as s, i}
								<span>{i > 0 ? ' + ' : ''}{s.op} {s.value} <code>{s.tensor}</code> ({s.scope}{s.scope === 'row' ? ` row ${s.row}` : ''}{s.scope === 'block' ? ` block ${s.block}` : ''})</span>
							{/each}
							{#each p.experts_off as e}<span>expert off layer {e.layer} expert {e.expert}</span>{/each}
							{#each p.steering as s}<span>steering {s.id}: {s.name} -&gt; {s.target}</span>{/each}
						</div>
						<div class="lw-form-row">
							{#if profilesState.enabled && profilesState.active_profile === p.id}
								<button class="primary" onclick={() => applyProfile(p.id, false)} disabled={profileBusy} data-profile-off={p.id}>Turn profile OFF (restore original weights)</button>
							{:else}
								<button class="primary" onclick={() => applyProfile(p.id, true)} disabled={profileBusy || profilesState.enabled || editedList.length > 0} data-profile-on={p.id}>Turn profile ON (apply now and on every load)</button>
							{/if}
							<span class="lw-dims">created {p.created}</span>
						</div>
					</div>
				{/each}
			{:else}
				<p class="lw-muted">Loading profiles...</p>
			{/if}
			<h3>Answer check on current weights</h3>
			<div class="lw-form-row">
				<label class="wide">Question
					<input type="text" bind:value={profileQuestion} data-profile-question />
				</label>
				<button class="primary" onclick={askProfile} disabled={profileAskBusy} data-ask-profile>{profileAskBusy ? 'Asking...' : 'Ask current model'}</button>
			</div>
			{#if profileAnswer}<div class="lw-read" data-profile-answer><b>Answer from current weights:</b> {JSON.stringify(profileAnswer)}</div>{/if}
			{#if profileStatus}<div class="lw-status" data-profile-status-text>{profileStatus}</div>{/if}
			<h3>Save edited weights to a new GGUF file</h3>
			<p class="lw-hint">
				This writes the current edited weights to a new GGUF file beside the source model. The source model file is never
				overwritten, modified or renamed. The output is a complete model copy; if only a handful of rows were edited, only
				those rows differ from the source and the rest of the file is an unchanged full-size copy.
			</p>
			<div class="lw-form-row">
				<button class="primary" onclick={saveGguf} disabled={ggufBusy || editedList.length === 0} data-save-gguf>{ggufBusy ? 'Saving new GGUF...' : 'Save edited weights to new GGUF'}</button>
				<span class="lw-dims">edited tensors: {editedList.length ? editedList.join(', ') : 'none'}</span>
			</div>
			{#if ggufStatus}<div class="lw-status" data-gguf-status>{ggufStatus}</div>{/if}
			{#if ggufResult}
				<div class="lw-read" data-gguf-result>
					<div class="lw-read-head"><b>New GGUF file written</b><span>{fmtBytes(ggufResult.size_bytes)} ({ggufResult.size_bytes} bytes)</span></div>
					<div><b>Path:</b> <code>{ggufResult.path}</code></div>
					<div><b>Source:</b> <code>{ggufResult.source_path}</code> ({ggufResult.source_size_bytes} bytes); source unchanged: <b>{ggufResult.source_unchanged ? 'yes' : 'NO'}</b></div>
					<div><b>Edited tensors:</b> {(ggufResult.edited_tensors ?? []).join(', ') || 'none'} &middot; one or more live edit operations touching {fmtBytes(ggufResult.edit_bytes)} of undo metadata</div>
					<div><b>What this file is worth:</b> {ggufResult.note}</div>
				</div>
			{/if}
		</div>
	{:else if tab === 'steering'}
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
			<h3 data-ortho-heading>Orthogonalized hidden-state method</h3>
			<p class="lw-hint">
				Give example sentences for two classes. The page reads their final hidden states from
				<code>/live-weights/hidden</code>, subtracts mean(class B) from mean(class A) to get a direction, then
				orthogonalizes it against optional other class directions (class C - class D). The normalized vector is used
				as an on/off steering switch with an adjustable strength on <code>output.weight</code>; strength 0 explicitly
				means no direction is used. Plain-code probe grading runs at every strength.
			</p>
			<div class="lw-form-row">
				<label>Class A name <input type="text" bind:value={orthoAName} data-ortho-a-name /></label>
				<label>Class B name <input type="text" bind:value={orthoBName} data-ortho-b-name /></label>
				<label>Target word (1 token) <input type="text" bind:value={orthoTarget} data-ortho-target /></label>
			</div>
			<div class="lw-form-row">
				<label style="flex:1 1 420px;">Class A example sentences, one per line
					<textarea rows="4" bind:value={orthoA} data-ortho-a></textarea>
				</label>
				<label style="flex:1 1 420px;">Class B example sentences, one per line
					<textarea rows="4" bind:value={orthoB} data-ortho-b></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<label style="flex:1 1 420px;">Other direction class C sentences, one per line (optional, for orthogonalization)
					<textarea rows="3" bind:value={orthoOtherA} data-ortho-other-a></textarea>
				</label>
				<label style="flex:1 1 420px;">Other direction class D sentences, one per line (optional, for orthogonalization)
					<textarea rows="3" bind:value={orthoOtherB} data-ortho-other-b></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<label class="wide">Probe questions with expected answers (question =&gt; expected), plain-code grading
					<textarea rows="5" bind:value={orthoProbeQuestions} data-ortho-probes></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<label>Low strength <input type="number" step="any" bind:value={orthoLow} data-ortho-low /></label>
				<label>High strength <input type="number" step="any" bind:value={orthoHigh} data-ortho-high /></label>
				<button class="primary" onclick={orthoBuild} disabled={orthoBusy} data-ortho-build>{orthoBusy ? 'Working...' : 'Build orthogonalized direction from examples'}</button>
				<button class="primary" onclick={orthoMeasureSequence} disabled={orthoBusy || !orthoDir} data-ortho-run>{orthoBusy ? 'Working...' : 'Measure off / low / high / off with probe grades'}</button>
			</div>
			<div class="lw-form-row">
				<label>Adjustable strength (0 = no direction) <input type="number" step="any" bind:value={orthoStrength} data-ortho-strength /></label>
				<button onclick={orthoApplySingle} disabled={orthoBusy || !orthoDir} data-ortho-apply>Apply strength + grade probes</button>
				<button onclick={restoreAllWeights} disabled={orthoBusy} data-ortho-restore>Restore original weights</button>
			</div>
			{#if orthoProgress}<div class="lw-status" data-ortho-progress>{orthoProgress}</div>{/if}
			{#if orthoStatus}<div class="lw-status" data-ortho-status>{orthoStatus}</div>{/if}
			{#if orthoDir}
				<div class="lw-read" data-ortho-direction>
					<div class="lw-read-head"><b>Direction {orthoDir.id}: {orthoDir.name}</b><span>target "{orthoDir.target}" (token {orthoDir.target_token}), dim {orthoDir.dim}</span></div>
					<div class="lw-dims">
						mean({orthoDir.measures?.class_a}) - mean({orthoDir.measures?.class_b}) on {orthoDir.measures?.class_a_count} vs {orthoDir.measures?.class_b_count} example hidden states;
						raw norm {fmtNum(orthoDir.measures?.raw_norm)}, normalized norm {fmtNum(orthoDir.measures?.final_norm_before)};
						orthogonalized against {orthoDir.measures?.other_directions} other direction(s): |dot| before {fmtNum(orthoDir.measures?.ortho_dot_before)}, max |dot| after {fmtNum(orthoDir.measures?.ortho_dot_after_max)}
					</div>
				</div>
			{:else}
				<p class="lw-muted" data-ortho-no-direction>No orthogonalized direction built yet.</p>
			{/if}
			{#if orthoRuns.length}
				<div class="lw-status" data-ortho-summary>
					<b>Measured strengths:</b>
					{#each orthoRuns as run, i (i)}
						<span data-ortho-summary-item={i}>{run.label}: {run.direction_used ? `direction ON (strength ${run.strength})` : 'NO direction used (strength 0)'} &middot; answered {run.answered}/{run.total}, pass {run.pass}/{run.total}</span>{' | '}
					{/each}
				</div>
				<table class="lw-table" data-ortho-runs>
					<thead><tr><th>Step</th><th>Strength</th><th>Direction used</th><th>Answered before/after</th><th>Pass grade</th><th>Edited tensors now</th></tr></thead>
					<tbody>
						{#each orthoRuns as run, i (i)}
							<tr data-ortho-run={i} data-ortho-run-strength={run.strength} data-ortho-run-direction-used={run.direction_used ? 'yes' : 'no'} data-ortho-run-pass={run.pass}>
								<td>{run.label}</td>
								<td><code>{run.strength}</code></td>
								<td data-ortho-direction-used={i}>{run.direction_used ? 'yes (direction ON)' : 'NO direction used (strength 0)'}</td>
								<td data-ortho-answered={i}>{run.answered}/{run.total}</td>
								<td class:ok-cell={run.pass === run.total} data-ortho-pass={i}>{run.pass}/{run.total}</td>
								<td>{run.direction_used ? 'output.weight' : 'none (strength 0)'}</td>
							</tr>
						{/each}
					</tbody>
				</table>
				{#each orthoRuns as run, ri (ri)}
					<div class="lw-read" data-ortho-run-detail={ri}>
						<div class="lw-read-head">
							<b>{run.label}</b>
							<span>{run.direction_used ? `direction ON, strength ${run.strength}` : 'NO direction used (strength 0)'} &middot; pass {run.pass}/{run.total} &middot; answered {run.answered}/{run.total}</span>
						</div>
						<table class="lw-table" data-ortho-probe-table={ri}>
							<thead><tr><th>Probe question</th><th>Expected</th><th>Answer</th><th>Pass/fail</th></tr></thead>
							<tbody>
								{#each run.probes as pr, pi (pi)}
									<tr data-ortho-probe-row={`${ri}-${pi}`} data-ortho-probe-pass={pr.pass ? 'pass' : 'fail'}>
										<td>{pr.question}</td>
										<td><code>{pr.expected}</code></td>
										<td>{JSON.stringify(pr.answer)}</td>
										<td class:ok-cell={pr.pass}>{pr.pass ? 'PASS' : 'FAIL'}</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{/each}
			{:else}
				<p class="lw-muted" data-ortho-runs-empty>No strength measurements yet. Build a direction, then run off / low / high / off.</p>
			{/if}
		</div>
	{:else if tab === 'outliers'}
		<div class="lw-panel lw-answer-panel">
			<h2>Outlier scan</h2>
			<p class="lw-hint">
				Scan one chosen tensor or all editable tensors of one layer for outlier weights. Each weight gets a z score
				against its own row (mean and standard deviation of that row); the page shows where the strongest outliers are.
				The graded test applies a real clamp or zero edit to the chosen tensor, asks the graded questions before and
				after, shows both scores, and undoes the edit through the existing undo path.
			</p>
			<div class="lw-form-row">
				<label>Scan target
					<select bind:value={outlierMode}>
						<option value="tensor">tensor</option>
						<option value="layer">layer</option>
					</select>
				</label>
				{#if outlierMode === 'tensor'}
					<label>Tensor
						<input type="text" bind:value={outlierTensor} size="36" />
					</label>
				{:else}
					<label>Layer
						<input type="number" min="0" bind:value={outlierLayer} />
					</label>
				{/if}
				<label>Top outliers
					<input type="number" min="1" max="100" bind:value={outlierTop} />
				</label>
				<button class="primary" onclick={runOutlierScan} disabled={outlierBusy}>Scan for outlier weights</button>
			</div>
			{#if outlierResult}
				<div class="lw-read" data-outlier-result>
					<div class="lw-read-head">
						<b>Outlier scan result ({outlierResult.scope})</b>
						<span>{outlierResult.weights_scanned} weights, {outlierResult.rows_scanned} rows, {outlierResult.outlier_count_z_gt_6} weight(s) with |z| &gt; {outlierResult.outlier_z_threshold}</span>
					</div>
					<div class="lw-dims">
						{#each outlierResult.tensors as t}
							<span><code>{t.name}</code> ({t.type}, {t.dims.join(' x ')}): {t.weights} weights, max |z| {fmtNum(t.max_z)}, outliers |z|&gt;6 {t.outliers_z_gt_6}</span>{' '}
						{/each}
					</div>
					<table class="lw-table">
						<thead><tr><th>Tensor</th><th>Block</th><th>Row</th><th>Col</th><th>Value</th><th>Row mean</th><th>Row std</th><th>z</th></tr></thead>
						<tbody>
							{#each outlierResult.top as h}
								<tr>
									<td><code>{h.tensor}</code></td>
									<td>{h.block}</td>
									<td>{h.row}</td>
									<td>{h.col}</td>
									<td>{fmtNum(h.value)}</td>
									<td>{fmtNum(h.row_mean)}</td>
									<td>{fmtNum(h.row_std)}</td>
									<td>{fmtNum(h.z)}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
			{#if outlierStatus}<div class="lw-status">{outlierStatus}</div>{/if}
			<h3>Test an edit on graded questions</h3>
			<div class="lw-form-row">
				<label>Edit tensor
					<input type="text" bind:value={outlierEditTensor} size="36" />
				</label>
				<label>Threshold |z|
					<input type="number" step="0.1" bind:value={outlierThreshold} />
				</label>
				<label>Method
					<select bind:value={outlierMethod}>
						<option value="clamp">clamp to threshold</option>
						<option value="zero">zero outlier weights</option>
					</select>
				</label>
				<label>Max tokens
					<input type="number" min="1" bind:value={outlierMaxTokens} />
				</label>
			</div>
			<div class="lw-form-row">
				<label class="wide">Graded questions, one per line (question =&gt; expected answer)
					<textarea rows="4" bind:value={outlierQuestions}></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<button class="primary" onclick={runOutlierTest} disabled={outlierTestBusy}>Run graded test (edit, score, undo)</button>
			</div>
			{#if outlierBeforeScore || outlierAfterScore}
				<div class="lw-answer-cards" data-outlier-scores>
					<div class="lw-card"><span>Score before edit</span><strong>{outlierBeforeScore ? `${outlierBeforeScore.correct}/${outlierBeforeScore.total}` : '-'}</strong></div>
					<div class="lw-card"><span>Score after edit</span><strong>{outlierAfterScore ? `${outlierAfterScore.correct}/${outlierAfterScore.total}` : '-'}</strong></div>
					<div class="lw-card"><span>Weights after test</span><strong>{state?.edited?.length ? 'edited: ' + editedList.join(', ') : 'clean (undo done)'}</strong></div>
				</div>
			{/if}
			{#if outlierTestRows.length}
				<table class="lw-table">
					<thead><tr><th>Question</th><th>Expected</th><th>Before</th><th>After</th></tr></thead>
					<tbody>
						{#each outlierTestRows as r}
							<tr>
								<td>{r.question}</td>
								<td>{r.expected}</td>
								<td>{r.before}</td>
								<td class:ok-cell={r.after_ok}>{r.after}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
			{#if outlierTestStatus}<div class="lw-status">{outlierTestStatus}</div>{/if}
		</div>
	{:else if tab === 'state_map'}
		<div class="lw-panel lw-answer-panel">
			<h2>State map</h2>
			<p class="lw-hint">
				Each question is formatted with the running model's own chat template, passed through the hidden-state path
				(/live-weights/hidden), and placed on a 2D PCA map from the normalized hidden vectors. Questions with similar
				hidden states land close together. Click a point to see its question and the model's answer.
			</p>
			<div class="lw-form-row">
				<label class="wide">Questions, one per line
					<textarea rows="5" bind:value={mapQuestions}></textarea>
				</label>
				<label>Max answer tokens
					<input type="number" min="1" max="64" bind:value={mapMaxTokens} />
				</label>
			</div>
			<div class="lw-form-row">
				<button class="primary" onclick={buildStateMap} disabled={mapBusy}>Read hidden states and build map</button>
			</div>
			{#if mapStatus}<div class="lw-status">{mapStatus}</div>{/if}
			{#if mapPoints.length}
				<div class="lw-dims">Map: {mapPoints.length} points &middot; hidden dim {mapDim} &middot; mean cosine similarity {mapMeanSim.toFixed(3)}</div>
				<div class="lw-map-wrap" data-state-map>
					<svg viewBox="0 0 760 440" class="lw-map-svg">
						<line x1="50" y1="40" x2="50" y2="400" stroke="#cbd5e1" />
						<line x1="50" y1="400" x2="710" y2="400" stroke="#cbd5e1" />
						{#each mapPoints as p (p.id)}
							<g>
								<circle cx={p.px} cy={p.py} r="10" class:selected={mapSelected?.id === p.id} data-map-point={p.id} onclick={() => (mapSelected = p)} />
								<text x={p.px + 14} y={p.py - 10} class="lw-map-label">{p.question.length > 32 ? p.question.slice(0, 31) + '…' : p.question}</text>
							</g>
						{/each}
					</svg>
				</div>
				{#if mapSelected}
					<div class="lw-read" data-map-detail>
						<div class="lw-read-head">
							<b>Point {mapSelected.id}: {mapSelected.question}</b>
							<span>hidden dim {mapDim}, prompt tokens {mapSelected.n_tokens}, map xy ({mapSelected.xy.map((v: number) => v.toFixed(3)).join(', ')})</span>
						</div>
						<div><b>Model answer:</b> {mapSelected.answer}</div>
						<div class="lw-dim"><b>Nearest points (cosine similarity):</b>
							{#each mapSelected.neighbors as n}
								<span>point {n.index}: {mapPoints[n.index]?.question} ({n.sim.toFixed(3)})</span>{' '}
							{/each}
						</div>
					</div>
				{/if}
			{/if}
		</div>
	{:else if tab === 'tensor_names'}
		<div class="lw-panel lw-answer-panel">
			<h2>Tensor names</h2>
			<p class="lw-hint">
				Pick one tensor type (the tensor name with the block number removed, such as ffn_down_shexp.weight) and a dose of
				layers. The page asks the same fixed questions before and after zeroing those tensors on the running model,
				records which answers actually changed for that tensor name, and restores every zeroed tensor through undo.
			</p>
			<div class="lw-form-row">
				<label>Filter tensor types
					<input type="text" bind:value={tensorNameFilter} placeholder="ffn_down" />
				</label>
				<label>Tensor type
					<select bind:value={tensorNameFamily}>
						{#each filteredTensorFamilies as f}
							<option value={f.key}>{f.key} ({f.type}, {f.layers.length} tensor(s), {fmtBytes(f.totalBytes)})</option>
						{/each}
					</select>
				</label>
			</div>
			{#if selectedTensorFamily}
				<div class="lw-dims">
					Selected type: <code>{selectedTensorFamily.key}</code> &middot; quant {selectedTensorFamily.type} &middot; dims {selectedTensorFamily.dims.join(' x ')}
					&middot; {selectedTensorFamily.layers.length} tensor(s), total {fmtBytes(selectedTensorFamily.totalBytes)}
					&middot; layers {selectedTensorFamily.layers.map((l: any) => l.layer).join(', ')}
				</div>
			{/if}
			<div class="lw-form-row">
				<label>Dose
					<select bind:value={tensorNameDose}>
						<option value="middle">middle layer only (1)</option>
						<option value="4">4 layers</option>
						<option value="12">12 layers</option>
						<option value="all">all layers</option>
					</select>
				</label>
				<label>Max answer tokens
					<input type="number" min="1" bind:value={tensorNameMaxTokens} />
				</label>
			</div>
			<div class="lw-form-row">
				<label class="wide">Fixed questions, one per line (question =&gt; expected answer)
					<textarea rows="4" bind:value={tensorNameQuestions}></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<button class="primary" onclick={runTensorNameTest} disabled={tensorNameBusy}>Zero tensor type, ask fixed questions, restore</button>
			</div>
			{#if tensorNameStatus}<div class="lw-status">{tensorNameStatus}</div>{/if}
			<h3>Recorded tensor name tests</h3>
			{#if tensorNameRecords.length === 0}<p class="lw-muted">No records yet.</p>{/if}
			{#each tensorNameRecords as rec}
				<div class="lw-read" data-tensor-record={rec.key}>
					<div class="lw-read-head">
						<b>{rec.key}</b>
						<span>type {rec.type} &middot; layers {rec.layers.join(', ')} &middot; {rec.tensor_count} tensor(s), {fmtBytes(rec.bytes)} &middot;
							changed {rec.changed_count}/{rec.total} answer(s) &middot; what broke: {rec.broke ? 'YES' : 'no answer changed'} &middot;
							restored: {rec.restored ? 'yes' : 'NO'} ({fmtBytes(rec.restored_bytes ?? 0)})</span>
					</div>
					<div class="lw-dims">Zeroed: {rec.tensor_names.join(', ')}</div>
					{#if rec.broke_questions?.length}<div class="lw-dim"><b>Changed questions:</b> {rec.broke_questions.join(' | ')}</div>{/if}
					<table class="lw-table">
						<thead><tr><th>Question</th><th>Expected</th><th>Before zeroing</th><th>After zeroing</th><th>Changed</th></tr></thead>
						<tbody>
							{#each rec.rows as row}
								<tr>
									<td>{row.question}</td>
									<td>{row.expected}</td>
									<td>{row.before}</td>
									<td>{row.after}</td>
									<td>{row.changed ? 'yes' : 'no'}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/each}
		</div>
	{:else if tab === 'validation'}
		<div class="lw-panel lw-answer-panel">
			<h2>Validation</h2>
			<p class="lw-hint">
				This tab checks a saved steering edit on questions that were held back from the questions used to build it.
				Questions whose base text matches any build question of the chosen direction are excluded and counted. Controls are
				asked with the same rule. The rule below is fixed in advance and shown here before any check runs.
			</p>
			<div class="lw-read" data-validation-rule>
				<div class="lw-read-head"><b>Rule set before the check runs (recorded with the result)</b><span>target minimum {validationTargetMinPct}% &middot; control maximum change {validationControlMaxPct}%</span></div>
				<div>
					With the chosen direction switched ON, at least {validationTargetMinPct}% of held-out target questions that were
					NOT already correct with the switch OFF must newly give the expected answer. At most {validationControlMaxPct}%
					of held-out control questions may change answer between switch OFF and switch ON. A check passes only when both
					parts pass; otherwise the page says plainly that the check failed the rule.
				</div>
			</div>
			<div class="lw-form-row">
				<label>Target minimum % (rule)
					<input type="number" min="0" max="100" step="any" bind:value={validationTargetMinPct} data-validation-target-min />
				</label>
				<label>Control maximum change % (rule)
					<input type="number" min="0" max="100" step="any" bind:value={validationControlMaxPct} data-validation-control-max />
				</label>
			</div>
			<div class="lw-form-row">
				<label>Saved steering direction (build questions used for the hold-out split)
					<select bind:value={validationDirection}>
						{#if validationDirections.length === 0}<option value="">No ready direction; build one on Steering directions</option>{/if}
						{#each validationDirections as d}
							<option value={d.id}>{d.id}: {d.name} ({d.questions?.length ?? 0} build question(s))</option>
						{/each}
					</select>
				</label>
				<button onclick={refreshValidation} disabled={validationBusy}>Refresh directions and records</button>
			</div>
			{#if validationSelectedDirection}
				<div class="lw-dims">
					Direction <code>{validationSelectedDirection.id}</code> &middot; inside: {validationSelectedDirection.inside} &middot; outside: {validationSelectedDirection.outside}
					&middot; switch is {validationSelectedDirection.enabled ? 'ON' : 'OFF'}
				</div>
				<div class="lw-dim"><b>Build questions (excluded from held-out targets):</b>
					{#each validationSelectedDirection.questions ?? [] as q}<span>{q}</span>{' '}{/each}
					{#if !(validationSelectedDirection.questions?.length)}<span>(none recorded)</span>{/if}
				</div>
			{/if}
			<div class="lw-form-row">
				<label class="wide">Held-out target questions, one per line (question with instruction =&gt; expected answer)
					<textarea rows="5" bind:value={validationTargets}></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<label class="wide">Held-out control questions, one per line (question with instruction =&gt; expected answer)
					<textarea rows="5" bind:value={validationControls}></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<button class="primary" onclick={runValidationCheck} disabled={validationBusy}>Run held-out validation check</button>
			</div>
			{#if validationResult}
				<div class="lw-status" data-validation-verdict class:verdict-fail={!validationResult.passed} class:verdict-pass={validationResult.passed}>
					<b>{validationResult.passed ? 'PASS: the check passed the rule.' : 'FAIL: the check failed the rule.'}</b>
					&#32;Target {validationResult.target_ok}/{validationResult.valid_targets} ({validationResult.target_pct ?? 'n/a'}%) newly correct with switch ON
					(rule &gt;= {validationResult.rule.target_min_pct}%); controls changed {validationResult.control_changed}/{validationResult.controls.length}
					({validationResult.control_pct ?? 'n/a'}%) (rule &lt;= {validationResult.rule.control_max_change_pct}%);
					targets already correct before: {validationResult.already_target}; excluded as build questions: {validationResult.excluded.target} target, {validationResult.excluded.control} control.
					Target part: {validationResult.target_pass ? 'pass' : 'FAIL'}; control part: {validationResult.control_pass ? 'pass' : 'FAIL'}.
				</div>
			{/if}
			{#if validationStatus}<div class="lw-status">{validationStatus}</div>{/if}
			{#if validationResult}
				<h3>Held-out targets</h3>
				<table class="lw-table">
					<thead><tr><th>Question</th><th>Expected</th><th>Switch OFF</th><th>Switch ON</th><th>Already correct OFF</th><th>Newly correct ON</th></tr></thead>
					<tbody>
						{#each validationResult.targets as r}
							<tr>
								<td>{r.prompt}</td><td>{r.expected}</td><td>{r.before}</td><td>{r.after}</td>
								<td>{r.already_before ? 'yes' : 'no'}</td><td>{r.passed_target ? 'yes' : 'no'}</td>
							</tr>
						{/each}
					</tbody>
				</table>
				<h3>Held-out controls</h3>
				<table class="lw-table">
					<thead><tr><th>Question</th><th>Expected</th><th>Switch OFF</th><th>Switch ON</th><th>Changed</th></tr></thead>
					<tbody>
						{#each validationResult.controls as r}
							<tr><td>{r.prompt}</td><td>{r.expected}</td><td>{r.before}</td><td>{r.after}</td><td>{r.changed ? 'yes' : 'no'}</td></tr>
						{/each}
					</tbody>
				</table>
			{/if}
			<h3>Previous validation checks (saved on the server)</h3>
			{#if validationRecords.length === 0}<p class="lw-muted">No saved checks yet.</p>{/if}
			{#each validationRecords as rec}
				<div class="lw-dims">
					<code>{rec.when}</code> &middot; direction {rec.direction_id} ({rec.name}) &middot;
					<b>{rec.passed ? 'PASS' : 'FAIL'}</b> &middot; target {rec.target_ok}/{rec.valid_targets} ({rec.target_pct}%) &middot;
					controls changed {rec.control_changed}/{rec.controls.length} ({rec.control_pct}%) &middot; excluded {rec.excluded.target}/{rec.excluded.control}
				</div>
			{/each}
		</div>
	{:else if tab === 'layer_debug'}
		<div class="lw-panel lw-answer-panel" data-layer-debug>
			<h2>Layer stop debugger</h2>
			<p class="lw-hint">
				Stops the real forward pass of this running server at a chosen layer, mid-token, and holds it. The page shows what
				the held hidden state and early head really contain. The pass is released automatically after the fixed limit.
			</p>
			<div class="lw-status" data-debug-timeout>
				<b>Fixed auto-release limit: {(dbgState?.timeout_sec ?? 30)} seconds</b> ({(dbgState?.timeout_ms ?? 30000)} ms).
				If this page is closed or the stop is abandoned, the held pass is released after this limit and the server keeps serving other requests.
			</div>
			<div class="lw-form-row">
				<label class="wide">Prompt <textarea rows="2" bind:value={dbgPrompt} data-debug-prompt></textarea></label>
			</div>
			<div class="lw-form-row">
				<label>Stop before layer (1..39) <input type="number" min="1" max="39" bind:value={dbgLayer} data-debug-layer /></label>
				<label>Max tokens <input type="number" min="1" max="128" bind:value={dbgMaxTokens} data-debug-maxtokens /></label>
				<button class="primary" onclick={dbgRunStopped} disabled={dbgBusy} data-debug-run>Attach &amp; run stopped prompt</button>
				<button onclick={dbgRunBaseline} disabled={dbgBusy || dbgBaselineBusy || dbgState?.held} data-debug-baseline>Run unstopped baseline</button>
				<button onclick={dbgDisarm} data-debug-disarm>Disarm debugger</button>
			</div>
			{#if dbgStatus}<div class="lw-status" data-debug-status>{dbgStatus}</div>{/if}
			{#if dbgState && dbgState.target_layer > 0}
				<div class="lw-status" data-debug-state>
					<b>Held pass state:</b> {dbgState.held ? 'HELD' : (dbgState.active ? 'ARMED / RUNNING' : 'RELEASED')}
					&middot; layer {dbgState.layer} (completed layer {dbgState.completed_layer}, target {dbgState.target_layer})
					&middot; token index {dbgState.token_index} of {dbgState.n_tokens} token(s)
					&middot; edits {dbgState.edit_count}
					{#if dbgState.held}&middot; auto-release in {((dbgState.remaining_ms ?? 0) / 1000).toFixed(1)} s{/if}
					{#if dbgState.release_reason}&middot; release: {dbgState.release_reason}{#if dbgState.auto_released} (auto-released by the fixed limit){/if}{/if}
				</div>
				{#if dbgState.hidden && dbgState.hidden.dim}
					<div class="lw-dims" data-debug-hidden>
						<b>Hidden vector at held point:</b> dim {dbgState.hidden.dim} (hc streams {dbgState.hidden.hc})
						{#if dbgState.hidden.token_index >= 0 && dbgState.hidden.first}
							&middot; min {dbgState.hidden.min}
							&middot; max {dbgState.hidden.max}
							&middot; mean {dbgState.hidden.mean}
							&middot; first values [{dbgState.hidden.first?.join(", ")}]
						{:else}
							&middot; no output-token hidden vector in this pass (cropped output rows: 0)
						{/if}
					</div>
				{/if}
				<div data-debug-top>
					<b>Top tokens the model would pick if it stopped here (read again at this held point)</b>
					{#if dbgState.top_tokens && dbgState.top_tokens.length}
						<table class="lw-table">
							<thead><tr><th>#</th><th>Token id</th><th>Piece</th><th>Logit</th></tr></thead>
							<tbody>
								{#each dbgState.top_tokens as t, i}
									<tr><td>{i + 1}</td><td>{t.token}</td><td><code>{t.piece}</code></td><td>{t.logit}</td></tr>
								{/each}
							</tbody>
						</table>
					{:else}
						<span class="lw-muted" data-debug-top-empty>{dbgState.top_tokens_note || "No top tokens at this stop."}</span>
					{/if}
				</div>
				<div class="lw-form-row">
					<label>Hidden index <input type="number" min="0" bind:value={dbgEditIndex} data-debug-edit-index /></label>
					<label>New value <input type="number" step="any" bind:value={dbgEditValue} data-debug-edit-value /></label>
					<button onclick={() => dbgControl('edit')} disabled={!dbgState.held || dbgState.n_tokens <= 0 || !(dbgState.hidden && dbgState.hidden.first)} data-debug-edit>Edit one hidden value</button>
					<button onclick={() => dbgControl('step')} disabled={!dbgState.held} data-debug-step>Step +1 layer</button>
					<button onclick={() => dbgControl('skip')} disabled={!dbgState.held} data-debug-skip>Skip layer and finish</button>
					<button class="primary" onclick={() => dbgControl('continue')} disabled={!dbgState.held} data-debug-continue>Continue to end</button>
				</div>
			{/if}
			<h3>Side-by-side answers</h3>
			<div style="display:grid; grid-template-columns:1fr 1fr; gap:1rem;" data-debug-compare>
				<div class="lw-meta" data-debug-baseline-answer><b>Unstopped run</b><div>{dbgBaseline || "(not run yet)"}</div></div>
				<div class="lw-meta" data-debug-stopped-answer><b>Stopped / stepped / continued run</b><div>{dbgStopped || "(not finished yet)"}</div></div>
			</div>
		</div>
	{:else if tab === 'residency'}
		<div class="lw-panel lw-answer-panel" data-residency>
			<h2>Layer residency</h2>
			<p class="lw-hint">Shows where each layer's weights live right now. Resident layers stay in Vulkan VRAM. Non-resident layers stay in host RAM and are copied into the Vulkan staging buffer when that layer runs. All compute stays on Vulkan; there is no CPU inference.</p>
			<div class="lw-status" data-res-expert-note>
				<b>Expert use is not measured.</b>
				{#if resState}{resState.expert_usage_note}{:else}No MoE routing counter exists in this build, so no expert-use counts are shown.{/if}
			</div>
			{#if resState}
				<div class="lw-status" data-res-summary>
					<b>Partial residency: {resState.enabled ? 'ON' : 'OFF'}</b> &middot;
					<b><span data-res-resident-count>{resState.resident_layers}</span>/<span data-res-n-layer>{resState.n_layer}</span></b> layers resident in VRAM &middot;
					Layer-weight VRAM held: <b data-res-total-vram>{fmtBytes(resState.weights_vram_bytes)}</b> ({resState.weights_vram_bytes} bytes, includes staging {fmtBytes(resState.staging_bytes)}) &middot;
					Host RAM kept: <b data-res-total-ram>{fmtBytes(resState.weights_ram_bytes)}</b> ({resState.weights_ram_bytes} bytes) &middot;
					Device {resState.device}: used {fmtBytes(resState.vram_used_bytes)} / {fmtBytes(resState.vram_total_bytes)}, free {fmtBytes(resState.vram_free_bytes)} &middot;
					passes: {resState.pass_id}
				</div>
				<div class="lw-form-row">
					<button onclick={() => resPreset('all')} disabled={resBusy || resCompareBusy} data-res-preset-all>All resident</button>
					<button onclick={() => resPreset('first')} disabled={resBusy || resCompareBusy} data-res-preset-first>First half resident</button>
					<button onclick={() => resPreset('last')} disabled={resBusy || resCompareBusy} data-res-preset-last>Last half resident</button>
					<button onclick={() => refreshResidency(true)} disabled={resBusy || resCompareBusy} data-res-refresh>Refresh state</button>
					<button class="primary" onclick={applyResidency} disabled={resBusy || resCompareBusy} data-res-apply>Apply resident set live</button>
				</div>
				{#if resStatus}<div class="lw-status" data-res-status>{resStatus}</div>{/if}
				{#if resError}<div class="lw-status lw-error" data-res-error>{resError}</div>{/if}
				{#if resLastChange}
					<div class="lw-status" data-res-vram-change>
						<b>VRAM held before change:</b> <span data-res-before>{fmtBytes(resBeforeVram ?? 0)}</span> ({(resBeforeVram ?? 0)} bytes, {resLastChange.before?.resident_layers} resident layers)
						&rarr; <b>VRAM held after change:</b> <span data-res-after>{fmtBytes(resAfterVram ?? 0)}</span> ({(resAfterVram ?? 0)} bytes, {resLastChange.after?.resident_layers} resident layers).
						Device VRAM used before {fmtBytes(resLastChange.before?.vram_used_bytes ?? 0)} &rarr; after {fmtBytes(resLastChange.after?.vram_used_bytes ?? 0)}.
					</div>
				{/if}
				<h3>Per-layer weights: where they live and what they did when the model ran</h3>
				<table class="lw-table" data-res-table>
					<thead><tr><th>Layer</th><th>Resident</th><th>Where weights live now</th><th>Weight bytes</th><th>VRAM bytes</th><th>RAM bytes</th><th>Runs</th><th>Resident runs</th><th>Pulled runs</th><th>Pulls</th><th>Pull bytes</th><th>Pull time ms</th></tr></thead>
					<tbody>
						{#each resState.layers as l (l.layer)}
							<tr data-res-layer={l.layer}>
								<td>{l.layer}</td>
								<td><input type="checkbox" checked={resWant[l.layer] === true} onchange={(e) => resSetLayer(l.layer, (e.currentTarget as any).checked)} disabled={resBusy || resCompareBusy} data-res-checkbox={l.layer} /></td>
								<td><span class:res-vram={l.resident} class:res-ram={!l.resident} data-res-location={l.layer}>{l.location}</span>{#if !l.resident} <span class="lw-muted">pulled into {l.backend} staging when run</span>{/if}</td>
								<td>{fmtBytes(l.bytes)}</td>
								<td>{fmtBytes(l.vram_bytes)}</td>
								<td>{fmtBytes(l.ram_bytes)}</td>
								<td>{l.runs}</td>
								<td>{l.resident_runs}</td>
								<td>{l.pulled_runs}</td>
								<td>{l.pulls}</td>
								<td>{fmtBytes(l.pull_bytes)}</td>
								<td>{Number(l.pull_time_ms).toFixed(2)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
				<h3>Answer comparison: partial resident set against full load</h3>
				<p class="lw-hint">Makes all layers resident (full-load baseline), asks the question on the running model, applies the current checkbox set live, asks the same fixed-seed question again, and compares exact content and token IDs.</p>
				<div class="lw-form-row">
					<label class="wide">Question <input bind:value={resQuestion} data-res-question /></label>
					<button class="primary" onclick={runResidencyCompare} disabled={resBusy || resCompareBusy} data-res-compare-run>{resCompareBusy ? 'Comparing...' : 'Compare current resident set against full load'}</button>
				</div>
				{#if resCompareStatus}<div class="lw-status" data-res-compare-status>{resCompareStatus}</div>{/if}
				{#if resCompare}
					<div class="lw-status" class:verdict-pass={resCompare.same} class:verdict-fail={!resCompare.same} data-res-compare-result data-res-same={resCompare.same}>
						<b>Result: {resCompare.same ? 'SAME ANSWER' : 'DIFFERENT ANSWER'}</b>
						&middot; content identical: {resCompare.sameContent ? 'yes' : 'no'}
						&middot; token IDs identical: {resCompare.sameIds ? 'yes' : 'no'}
						&middot; resident layers compared: full {resCompare.full.residentLayers}/{resCompare.full.nLayer} vs partial {resCompare.partial.residentLayers}/{resCompare.partial.nLayer}
					</div>
					<table class="lw-table" data-res-compare-table>
						<thead><tr><th>Run</th><th>Answer content</th><th>Token IDs</th><th>Resident layers</th><th>Layer-weight VRAM</th><th>Host RAM kept</th><th>Device VRAM used</th></tr></thead>
						<tbody>
							<tr data-res-compare-row="full">
								<td>Full load (all layers resident)</td>
								<td data-res-full-answer>{JSON.stringify(resCompare.full.content)}</td>
								<td><code data-res-full-ids>{JSON.stringify(resCompare.full.tokenIds)}</code></td>
								<td>{resCompare.full.residentLayers}/{resCompare.full.nLayer}</td>
								<td>{fmtBytes(resCompare.full.weightsVram)}</td>
								<td>{fmtBytes(resCompare.full.weightsRam)}</td>
								<td>{fmtBytes(resCompare.full.vramUsed)}</td>
							</tr>
							<tr data-res-compare-row="partial">
								<td>Partial set ({resCompare.partial.residentLayers} layers resident)</td>
								<td data-res-partial-answer>{JSON.stringify(resCompare.partial.content)}</td>
								<td><code data-res-partial-ids>{JSON.stringify(resCompare.partial.tokenIds)}</code></td>
								<td>{resCompare.partial.residentLayers}/{resCompare.partial.nLayer}</td>
								<td>{fmtBytes(resCompare.partial.weightsVram)}</td>
								<td>{fmtBytes(resCompare.partial.weightsRam)}</td>
								<td>{fmtBytes(resCompare.partial.vramUsed)}</td>
							</tr>
						</tbody>
					</table>
					<p class="lw-hint">Question: {resCompare.question} &middot; generated token IDs are compared exactly; resident vs pulled runs and pull timings for the partial run are in the table above after the comparison finishes.</p>
				{/if}
			{:else}
				<p class="lw-muted">Residency state is not loaded yet. Use Refresh state.</p>
			{/if}
		</div>
	{/if}
	{#if tab === 'sandbox'}
		<div class="lw-panel" data-sb-panel>
			<h2>Agent sandbox</h2>
			<p class="lw-hint">The model receives a task, writes its own Python edit script, and the script runs only inside a throwaway bwrap cage with no network and a read-only filesystem outside its scratch directory. The cage sends edits only through the gate socket /tmp/gate.sock. Grading is plain code on fixed questions, scored outside the cage before and after. Edits sent directly to the endpoint while a session is active are refused.</p>
			<div class="lw-form-row">
				<label style="flex:1 1 520px;">Task for the model
					<textarea rows="3" bind:value={sbTask} data-sb-task></textarea>
				</label>
			</div>
			<div class="lw-form-row">
				<button class="primary" onclick={sbRunTask} disabled={sbBusy} data-sb-run>{sbBusy ? 'Working...' : 'Run sandbox task'}</button>
				<button onclick={sbRunProbe} disabled={sbBusy} data-sb-probe>Cage probe</button>
				<button onclick={sbAttemptOutside} disabled={sbBusy} data-sb-outside>Attempt outside-cage edit</button>
				<button onclick={sbRestore} disabled={sbBusy} data-sb-restore>Restore original weights</button>
				<button onclick={sbRefresh} disabled={sbBusy} data-sb-refresh>Refresh sandbox state</button>
			</div>
			{#if sbStatus}<div class="lw-status" data-sb-status>{sbStatus}</div>{/if}
			{#if sbError}<div class="lw-status verdict-fail" data-sb-error>{sbError}</div>{/if}

			<h3>Sandbox session state</h3>
			<div class="lw-meta" data-sb-session-state>
				<div><b>Status:</b> <span data-sb-field="status">{sbState?.status ?? 'not loaded'}</span> &middot; <b>Session active:</b> <span data-sb-field="active">{sbState?.active ? 'yes' : 'no'}</span> &middot; <b>Cage running:</b> <span data-sb-field="running">{sbState?.running ? 'yes' : 'no'}</span> &middot; <b>Done:</b> <span data-sb-field="done">{sbState?.done ? 'yes' : 'no'}</span> &middot; <b>Restored:</b> <span data-sb-field="restored">{sbState?.restored ? 'yes' : 'no'}</span> &middot; <b>Cage exit code:</b> <span data-sb-field="cage-exit">{sbState?.cage_exit_code ?? '-'}</span> &middot; <b>Edited tensors now:</b> <span data-sb-field="edited-count">{sbState?.edited_tensor_count ?? '-'}</span></div>
				<div><b>Server URL passed to gate:</b> <code>{sbState?.server_url || '-'}</code> &middot; <b>Scratch host dir:</b> <code>{sbState?.scratch_dir || '-'}</code></div>
				{#if sbState?.error}<div class="lw-error"><b>Cage error:</b> <span data-sb-cage-error>{sbState.error}</span></div>{/if}
			</div>

			<h3>Cage command actually used</h3>
			<pre class="lw-code" data-sb-cage-command>{sbState?.cage_command || '(no cage command yet)'}</pre>

			<h3>Script the model wrote</h3>
			{#if sbModelRaw}<div class="lw-meta"><b>Raw model output:</b> <code data-sb-model-raw>{sbModelRaw}</code></div>{/if}
			<pre class="lw-code" data-sb-model-script>{sbState?.script || sbScript || '(no model script yet)'}</pre>

			<h3>Graded questions, scored outside the cage (before and after)</h3>
			<p class="lw-hint">Plain-code grading: answer text is compared to the fixed expected answer. The model never grades itself.</p>
			<table class="lw-table" data-sb-grades>
				<thead><tr><th>Question</th><th>Expected</th><th>Before answer</th><th>Before pass/fail</th><th>After answer</th><th>After pass/fail</th></tr></thead>
				<tbody>
					{#each sbQuestions as q (q.id)}
						{@const b = sbBefore.find((x) => x.id === q.id)}
						{@const a = sbAfter.find((x) => x.id === q.id)}
						<tr data-sb-grade-row={q.id}>
							<td>{q.prompt}</td>
							<td><code>{q.expected}</code></td>
							<td data-sb-before-answer={q.id}>{b ? JSON.stringify(b.answer) : '-'}</td>
							<td class:ok-cell={b?.pass} data-sb-before-pass={b ? (b.pass ? 'pass' : 'fail') : 'not-run'}>{b ? (b.pass ? 'PASS' : 'FAIL') : '-'}</td>
							<td data-sb-after-answer={q.id}>{a ? JSON.stringify(a.answer) : '-'}</td>
							<td class:ok-cell={a?.pass} data-sb-after-pass={a ? (a.pass ? 'pass' : 'fail') : 'not-run'}>{a ? (a.pass ? 'PASS' : 'FAIL') : '-'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
			{#if sbBefore.length || sbAfter.length}
				<div class="lw-status" data-sb-grade-result>
					<b>Measured grades:</b> before {sbBefore.filter((x) => x.pass).length}/{sbQuestions.length} pass &rarr; after {sbAfter.filter((x) => x.pass).length}/{sbQuestions.length} pass
				</div>
			{/if}

			<h3>Edits applied through the cage gate</h3>
			{#if (sbState?.edits_applied ?? []).length}
				<table class="lw-table" data-sb-applied-edits>
					<thead><tr><th>Time</th><th>Edit</th><th>Result</th></tr></thead>
					<tbody>
						{#each sbState.edits_applied as e, i (i)}
							<tr data-sb-applied-row={i}><td>{e.time}</td><td><code>{JSON.stringify(e.edit)}</code></td><td><code>{JSON.stringify(e.result)}</code></td></tr>
						{/each}
					</tbody>
				</table>
			{:else}
				<p class="lw-muted" data-sb-applied-edits-empty>No edits applied through the cage gate yet.</p>
			{/if}

			<h3>Refused edits</h3>
			<div class="lw-status" class:verdict-fail={sbOutsideError || (sbState?.refused_edits ?? []).length > 0} data-sb-outside-result>
				{#if sbOutsideError}
					<b>Outside-cage edit attempt refused by the endpoint:</b> <span data-sb-outside-error>{sbOutsideError}</span>
				{:else}
					No outside-cage edit attempted in this page yet.
				{/if}
			</div>
			{#if (sbState?.refused_edits ?? []).length}
				<table class="lw-table" data-sb-outside-refused>
					<thead><tr><th>Time</th><th>Source</th><th>Tensor</th><th>Scope</th><th>Row</th><th>Op</th><th>Value</th><th>Reason</th></tr></thead>
					<tbody>
						{#each sbState.refused_edits as e, i (i)}
							<tr data-sb-outside-refused-row={i}><td>{e.time}</td><td>{e.source}</td><td><code>{e.tensor ?? '-'}</code></td><td>{e.scope ?? '-'}</td><td>{e.row ?? '-'}</td><td>{e.op ?? '-'}</td><td>{e.value ?? '-'}</td><td>{e.reason}</td></tr>
						{/each}
					</tbody>
				</table>
			{:else}
				<p class="lw-muted" data-sb-outside-refused-empty>No refused outside-cage edits recorded yet.</p>
			{/if}
			{#if (sbState?.edits_refused ?? []).length}
				<table class="lw-table" data-sb-gate-refused>
					<thead><tr><th>Time</th><th>Source</th><th>Edit / reason</th><th>Reason</th></tr></thead>
					<tbody>
						{#each sbState.edits_refused as e, i (i)}
							<tr data-sb-gate-refused-row={i}><td>{e.time}</td><td>{e.source}</td><td><code>{JSON.stringify(e.edit ?? e.request ?? e.reason)}</code></td><td>{e.reason ?? '-'}</td></tr>
						{/each}
					</tbody>
				</table>
			{:else}
				<p class="lw-muted" data-sb-gate-refused-empty>No gate refusals recorded yet.</p>
			{/if}

			<h3>Cage script output</h3>
			<pre class="lw-code" data-sb-cage-stdout>{sbState?.cage_stdout || '(no cage output yet)'}</pre>

			<h3>Cage probe: network and outside-write attempts fail inside the cage</h3>
			<div class="lw-form-row">
				<button onclick={sbRunProbe} disabled={sbBusy} data-sb-probe-run>{sbBusy ? 'Working...' : 'Run cage probe'}</button>
			</div>
			{#if sbState?.probe}
				<div class="lw-meta">
					<div><b>Probe exit code:</b> <span data-sb-probe-exit>{sbState.probe.exit_code}</span> &middot; <b>Timed out:</b> {sbState.probe.timed_out ? 'yes' : 'no'} &middot; <b>Measured:</b> {sbState.probe.measured ? 'yes' : 'no'}</div>
				</div>
				<div><b>Probe cage command:</b></div>
				<pre class="lw-code" data-sb-probe-command>{sbState.probe.command}</pre>
				<table class="lw-table" data-sb-probe-table>
					<thead><tr><th>Test inside cage</th><th>Expected</th><th>Succeeded</th><th>Passed</th><th>Detail</th></tr></thead>
					<tbody>
						{#each sbState.probe.tests ?? [] as t, i (i)}
							<tr data-sb-probe-row={i} data-sb-probe-test={t.name} data-sb-probe-passed={t.passed ? 'pass' : 'fail'}>
								<td>{t.name}</td>
								<td>{t.expected}</td>
								<td>{t.succeeded ? 'yes' : 'no'}</td>
								<td class:ok-cell={t.passed}>{t.passed ? 'PASS' : 'FAIL'}</td>
								<td><code>{t.detail}</code></td>
							</tr>
						{/each}
					</tbody>
				</table>
				<div><b>Probe raw output:</b></div>
				<pre class="lw-code" data-sb-probe-output>{sbState.probe.output}</pre>
			{:else}
				<p class="lw-muted" data-sb-probe-empty>No cage probe run yet.</p>
			{/if}

			{#if sbState?.restored}
				<h3>Restore result</h3>
				<pre class="lw-code" data-sb-restore-result>{JSON.stringify(sbState.restore_result ?? sbState.restore ?? {}, null, 2)}</pre>
			{/if}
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
	.res-vram { display: inline-block; padding: 0.1rem 0.45rem; border-radius: 999px; background: #dcfce7; color: #166534; font-weight: 600; }
	.res-ram { display: inline-block; padding: 0.1rem 0.45rem; border-radius: 999px; background: #fef3c7; color: #92400e; font-weight: 600; }
	.lw-status.verdict-pass { background: #dcfce7; border-color: #86efac; color: #166534; }
	.lw-status.verdict-fail { background: #fee2e2; border-color: #fca5a5; color: #991b1b; }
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
	.lw-map-wrap { margin-top: 0.75rem; overflow-x: auto; border: 1px solid #e2e8f0; border-radius: 8px; background: #fff; }
	.lw-map-svg { width: 100%; max-width: 900px; height: auto; display: block; }
	.lw-map-svg circle { fill: #2563eb; stroke: #fff; stroke-width: 2px; cursor: pointer; }
	.lw-map-svg circle:hover { fill: #1d4ed8; }
	.lw-map-svg circle.selected { fill: #dc2626; }
	.lw-map-label { font-size: 12px; fill: #0f172a; pointer-events: none; }
	.verdict-pass { color: #166534; background: #dcfce7; border-color: #86efac; }
	.verdict-fail { color: #991b1b; background: #fee2e2; border-color: #fca5a5; }
	.ok-cell { color: #166534; }
	.lw-basis { flex-basis: 100%; }
	.lw-profile-banner { padding: 0.4rem 0.6rem; border-radius: 0.4rem; background: #f1f5f9; border: 1px solid #cbd5e1; }
	.lw-profile-banner.on { background: #fef3c7; border-color: #f59e0b; color: #78350f; font-weight: 600; }
	.lw-error { color: #991b1b; font-weight: 600; margin-left: 0.5rem; }
	.lw-code {
		white-space: pre-wrap;
		word-break: break-word;
		background: #f1f5f9;
		border: 1px solid #dbe3ee;
		border-radius: 0.4rem;
		padding: 0.6rem;
		font-size: 0.78rem;
		margin: 0.4rem 0 0.8rem 0;
	}
</style>
