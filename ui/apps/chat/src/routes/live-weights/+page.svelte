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

	let tab = $state<'editor' | 'answer'>('editor');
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
			<button class:active={tab === 'editor'} onclick={() => (tab = 'editor')}>Weight editor</button>
			<button class:active={tab === 'answer'} onclick={() => (tab = 'answer')}>Targeted answer edit</button>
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
	{:else}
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
</style>
