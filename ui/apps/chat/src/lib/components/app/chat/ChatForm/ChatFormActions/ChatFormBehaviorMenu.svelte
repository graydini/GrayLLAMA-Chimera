<script lang="ts">
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import { SlidersHorizontal } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';

	interface Props {
		disabled?: boolean;
	}

	let { disabled = false }: Props = $props();

	let open = $state(false);

	type ToggleKey = 'DECENSOR' | 'BEHAVIOR_LOOP' | 'BEHAVIOR_BOILERPLATE' | 'BEHAVIOR_EMOJI';
	type StrengthKey =
		| 'BEHAVIOR_LOOP_STRENGTH'
		| 'BEHAVIOR_BOILERPLATE_STRENGTH'
		| 'BEHAVIOR_EMOJI_STRENGTH';

	function strengthOf(value: unknown): number {
		const n = Number(value);
		if (!Number.isFinite(n)) return 0.35;
		return Math.min(1, Math.max(0, n));
	}

	let decensor = $derived(settingsStore.config[SETTINGS_KEYS.DECENSOR] === true);
	let loop = $derived(settingsStore.config[SETTINGS_KEYS.BEHAVIOR_LOOP] === true);
	let boilerplate = $derived(settingsStore.config[SETTINGS_KEYS.BEHAVIOR_BOILERPLATE] === true);
	let emoji = $derived(settingsStore.config[SETTINGS_KEYS.BEHAVIOR_EMOJI] === true);
	let loopStrength = $derived(strengthOf(settingsStore.config[SETTINGS_KEYS.BEHAVIOR_LOOP_STRENGTH]));
	let boilerplateStrength = $derived(
		strengthOf(settingsStore.config[SETTINGS_KEYS.BEHAVIOR_BOILERPLATE_STRENGTH])
	);
	let emojiStrength = $derived(
		strengthOf(settingsStore.config[SETTINGS_KEYS.BEHAVIOR_EMOJI_STRENGTH])
	);
	let activeCount = $derived(
		(decensor ? 1 : 0) + (loop ? 1 : 0) + (boilerplate ? 1 : 0) + (emoji ? 1 : 0)
	);

	// value under the thumb while dragging, committed to the server on release (change)
	let drafts: Partial<Record<StrengthKey, number>> = $state({});

	$effect(() => {
		if (!open) {
			drafts = {};
		}
	});

	function toggle(key: ToggleKey, checked: boolean) {
		settingsStore.updateConfig(SETTINGS_KEYS[key], checked);
	}

	function shown(key: StrengthKey, actual: number): number {
		const draft = drafts[key];
		return typeof draft === 'number' ? Math.round(draft * 100) / 100 : actual;
	}

	function preview(key: StrengthKey, value: number) {
		drafts = { ...drafts, [key]: value };
	}

	function commit(key: StrengthKey, value: number) {
		const next = { ...drafts };
		delete next[key];
		drafts = next;
		settingsStore.updateConfig(SETTINGS_KEYS[key], Math.round(value * 100) / 100);
	}
</script>

<Popover.Root bind:open>
	<Popover.Trigger {disabled}>
		{#snippet child({ props })}
			<button
				{...props}
				aria-label="Reply behaviour"
				class="relative inline-flex size-8 cursor-pointer items-center justify-center rounded-full bg-background text-caption shadow-(--elevation-key) transition hover:bg-muted-foreground/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60 max-md:size-9 dark:bg-muted-foreground/15 dark:text-secondary-foreground"
				title={activeCount > 0 ? `Reply behaviour: ${activeCount} on` : 'Reply behaviour'}
				type="button"
			>
				<SlidersHorizontal class={ICON_CLASS_DEFAULT} />

				{#if activeCount > 0}
					<span class="absolute top-1 right-1 size-1.5 rounded-full bg-primary"></span>
				{/if}
			</button>
		{/snippet}
	</Popover.Trigger>

	<Popover.Content
		align="end"
		aria-label="Reply behaviour"
		class="max-h-[calc(var(--bits-popover-content-available-height)-1rem)] w-80 overflow-y-auto rounded-xl p-3"
		role="dialog"
		side="top"
		sideOffset={8}
	>
		<div class="flex flex-col gap-3">
			<div class="flex flex-col gap-0.5">
				<h2 class="text-body-sm font-medium">Reply behaviour</h2>

				<p class="text-caption text-muted-foreground">
					Projection maps on the loaded model. They steer reply habits away while you chat. Each
					map has its own strength (0 to 1). First use on a model takes about a second per
					switch.
				</p>
			</div>

			<div class="flex flex-col gap-2 rounded-md border border-border/50 p-2">
				<label class="flex cursor-pointer items-start gap-2" for="behavior-decensor">
					<Checkbox
						checked={decensor}
						class="mt-0.5"
						id="behavior-decensor"
						onCheckedChange={(checked) => toggle('DECENSOR', checked === true)}
					/>

					<span class="flex flex-col gap-0.5">
						<span class="text-body-sm">Refusal ablation</span>

						<span class="text-caption text-muted-foreground">
							Projects the refusal direction out of the loaded model (decensor).
						</span>
					</span>
				</label>
			</div>

			<div class="flex flex-col gap-2 rounded-md border border-border/50 p-2">
				<label class="flex cursor-pointer items-start gap-2" for="behavior-loop">
					<Checkbox
						checked={loop}
						class="mt-0.5"
						id="behavior-loop"
						onCheckedChange={(checked) => toggle('BEHAVIOR_LOOP', checked === true)}
					/>

					<span class="flex flex-col gap-0.5">
						<span class="text-body-sm">No reasoning loops</span>

						<span class="text-caption text-muted-foreground">
							Stops "Wait, actually, let me reconsider..." self-correction loops in thinking.
						</span>
					</span>
				</label>

				<div class="flex items-center gap-2 pl-6">
					<input
						aria-label="No reasoning loops strength"
						class="h-1.5 w-full cursor-pointer accent-primary disabled:cursor-not-allowed disabled:opacity-40"
						disabled={!loop}
						max="1"
						min="0"
						step="0.05"
						type="range"
						value={shown('BEHAVIOR_LOOP_STRENGTH', loopStrength)}
						onchange={(e) =>
							commit('BEHAVIOR_LOOP_STRENGTH', Number(e.currentTarget.value))}
						oninput={(e) =>
							preview('BEHAVIOR_LOOP_STRENGTH', Number(e.currentTarget.value))}
					/>
					<span class="w-8 text-right text-caption text-muted-foreground tabular-nums">
						{shown('BEHAVIOR_LOOP_STRENGTH', loopStrength).toFixed(2)}
					</span>
				</div>
			</div>

			<div class="flex flex-col gap-2 rounded-md border border-border/50 p-2">
				<label class="flex cursor-pointer items-start gap-2" for="behavior-boilerplate">
					<Checkbox
						checked={boilerplate}
						class="mt-0.5"
						id="behavior-boilerplate"
						onCheckedChange={(checked) => toggle('BEHAVIOR_BOILERPLATE', checked === true)}
					/>

					<span class="flex flex-col gap-0.5">
						<span class="text-body-sm">No boilerplate</span>

						<span class="text-caption text-muted-foreground">
							Stops "Certainly! I'd be happy to help..." and "I hope this helps!" filler.
						</span>
					</span>
				</label>

				<div class="flex items-center gap-2 pl-6">
					<input
						aria-label="No boilerplate strength"
						class="h-1.5 w-full cursor-pointer accent-primary disabled:cursor-not-allowed disabled:opacity-40"
						disabled={!boilerplate}
						max="1"
						min="0"
						step="0.05"
						type="range"
						value={shown('BEHAVIOR_BOILERPLATE_STRENGTH', boilerplateStrength)}
						onchange={(e) =>
							commit('BEHAVIOR_BOILERPLATE_STRENGTH', Number(e.currentTarget.value))}
						oninput={(e) =>
							preview('BEHAVIOR_BOILERPLATE_STRENGTH', Number(e.currentTarget.value))}
					/>
					<span class="w-8 text-right text-caption text-muted-foreground tabular-nums">
						{shown('BEHAVIOR_BOILERPLATE_STRENGTH', boilerplateStrength).toFixed(2)}
					</span>
				</div>
			</div>

			<div class="flex flex-col gap-2 rounded-md border border-border/50 p-2">
				<label class="flex cursor-pointer items-start gap-2" for="behavior-emoji">
					<Checkbox
						checked={emoji}
						class="mt-0.5"
						id="behavior-emoji"
						onCheckedChange={(checked) => toggle('BEHAVIOR_EMOJI', checked === true)}
					/>

					<span class="flex flex-col gap-0.5">
						<span class="text-body-sm">No emoji</span>

						<span class="text-caption text-muted-foreground">
							Removes emoji from replies.
						</span>
					</span>
				</label>

				<div class="flex items-center gap-2 pl-6">
					<input
						aria-label="No emoji strength"
						class="h-1.5 w-full cursor-pointer accent-primary disabled:cursor-not-allowed disabled:opacity-40"
						disabled={!emoji}
						max="1"
						min="0"
						step="0.05"
						type="range"
						value={shown('BEHAVIOR_EMOJI_STRENGTH', emojiStrength)}
						onchange={(e) =>
							commit('BEHAVIOR_EMOJI_STRENGTH', Number(e.currentTarget.value))}
						oninput={(e) =>
							preview('BEHAVIOR_EMOJI_STRENGTH', Number(e.currentTarget.value))}
					/>
					<span class="w-8 text-right text-caption text-muted-foreground tabular-nums">
						{shown('BEHAVIOR_EMOJI_STRENGTH', emojiStrength).toFixed(2)}
					</span>
				</div>
			</div>
		</div>
	</Popover.Content>
</Popover.Root>
