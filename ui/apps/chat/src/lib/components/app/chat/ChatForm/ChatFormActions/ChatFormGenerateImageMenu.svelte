<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { ChevronDown, ImagePlus, Images } from '@lucide/svelte';
	import {
		GENERATE_IMAGE_COUNT_MAX,
		GENERATE_IMAGE_I2I_TASKS,
		GENERATE_IMAGE_TASKS,
		type GenerateImageI2ITask,
		type GenerateImageTask,
		ICON_CLASS_DEFAULT
	} from '#lib/constants/index.ts';
	import { AttachmentType, KeyboardKey } from '#lib/enums/index.ts';
	import type { GenerateImageOptions } from '#lib/services/index.ts';
	import { conversationsStore } from '#lib/stores/index.ts';
	import type { ChatUploadedFile } from '#lib/types/index.ts';

	interface Props {
		canGenerateImage?: boolean;
		canOpenImageOptions?: boolean;
		count?: string;
		disabled?: boolean;
		hasPrompt?: boolean;
		isGenerating?: boolean;
		uploadedFiles?: ChatUploadedFile[];
		onGenerateImage?: (options?: GenerateImageOptions) => void;
	}

	let {
		canGenerateImage = false,
		canOpenImageOptions = false,
		count = $bindable('1'),
		disabled = false,
		hasPrompt = true,
		isGenerating = false,
		onGenerateImage,
		uploadedFiles = []
	}: Props = $props();

	const TASK_LABELS: Record<GenerateImageTask | 'auto', string> = {
		auto: 'Auto (from prompt or image)',
		dense: 'Dense prediction (seg / depth / normal)',
		image_to_image: 'Image to image (edit)',
		text_to_image: 'Text to image'
	};
	const TASK_TRIGGER_LABELS: Record<GenerateImageTask | 'auto', string> = {
		auto: 'Auto',
		dense: 'Dense',
		image_to_image: 'Image edit',
		text_to_image: 'Text to image'
	};
	const TASK_OPTIONS: readonly (GenerateImageTask | 'auto')[] = ['auto', ...GENERATE_IMAGE_TASKS];

	const I2I_TASK_LABELS: Record<GenerateImageI2ITask, string> = {
		anime: 'Anime style',
		colorize: 'Colorize black & white',
		depth: 'Depth map',
		ghibli: 'Ghibli style',
		hed: 'HED soft edges',
		watercolor: 'Watercolor style'
	};

	interface SourceOption {
		key: string;
		label: string;
		name: string;
		dataUrl?: string;
		file?: File;
	}

	let open = $state(false);
	let task = $state<GenerateImageTask | 'auto'>('auto');
	let i2iTask = $state<GenerateImageI2ITask>('hed');
	let sourceKey = $state('');
	let caption = $state('');
	let seed = $state('');
	let width = $state('');
	let height = $state('');
	let keepTokens = $state(false);
	let isPreparing = $state(false);

	let sourceOptions = $derived.by((): SourceOption[] => {
		const options: SourceOption[] = [];

		for (const uploaded of uploadedFiles) {
			if (!uploaded.file.type.startsWith('image/')) continue;

			options.push({
				file: uploaded.file,
				key: `file:${uploaded.id}`,
				label: `Attached: ${uploaded.name}`,
				name: uploaded.name
			});
		}

		const messages = conversationsStore.activeMessages;

		for (let mi = messages.length - 1; mi >= 0; mi--) {
			const extras = messages[mi].extra;

			if (!extras) continue;

			for (let ei = extras.length - 1; ei >= 0; ei--) {
				const extra = extras[ei];

				if (extra.type !== AttachmentType.IMAGE) continue;

				const dataUrl = 'base64Url' in extra ? extra.base64Url : '';

				if (!dataUrl) continue;

				options.push({
					dataUrl,
					key: `conversation:${messages[mi].id}:${ei}`,
					label: `Conversation: ${extra.name || 'image'}`,
					name: extra.name || 'image.png'
				});
			}
		}

		return options;
	});

	let selectedSource = $derived(
		sourceOptions.find((option) => option.key === sourceKey) ?? sourceOptions[0]
	);
	// Auto takes its inputs as they are: text when there is a prompt, the image when
	// there is only an image. It does not change the selected mode in the menu.
	let usesSource = $derived(
		task === 'image_to_image' || task === 'dense' || (task === 'auto' && !hasPrompt)
	);
	let resolvedTask = $derived.by(
		(): GenerateImageTask =>
			task === 'auto' ? (usesSource ? 'image_to_image' : 'text_to_image') : task
	);
	let showCaption = $derived(
		task === 'image_to_image' && (i2iTask === 'hed' || i2iTask === 'depth')
	);
	let generateCount = $derived(resolvedTask === 'dense' ? 1 : parseCount(count));
	let generateLabel = $derived(
		isPreparing
			? 'Preparing image...'
			: generateCount > 1
				? `Generate ${generateCount} images`
				: 'Generate image'
	);
	let optionsDisabled = $derived(disabled || !canOpenImageOptions);
	let canSubmit = $derived.by(() => {
		if (!canGenerateImage || disabled || isPreparing) return false;

		if (task === 'text_to_image') return hasPrompt;

		if (task === 'auto') return hasPrompt || !!selectedSource;

		return !!selectedSource;
	});

	function handleTaskChange(value: string) {
		task = value as GenerateImageTask | 'auto';
	}

	function parseNumber(raw: string): number | undefined {
		const trimmed = raw.trim();

		if (!trimmed) return undefined;

		const value = Number(trimmed);

		return Number.isFinite(value) ? Math.trunc(value) : undefined;
	}

	function clampCount(parsed: number | undefined): number {
		if (parsed === undefined) return 1;

		return Math.min(GENERATE_IMAGE_COUNT_MAX, Math.max(1, parsed));
	}

	function parseCount(raw: string): number {
		return clampCount(parseNumber(raw));
	}

	function handleCountInput(raw: string) {
		const parsed = parseNumber(raw);

		if (parsed !== undefined) count = String(clampCount(parsed));
	}

	function normalizeCount() {
		count = String(parseCount(count));
	}

	function handleCountKeydown(event: KeyboardEvent) {
		if (event.key === KeyboardKey.ENTER) {
			event.preventDefault();
			count = String(generateCount);

			if (canSubmit) void handleGenerate();
		}
	}

	function readFileDataUrl(file: File): Promise<string> {
		return new Promise((resolve, reject) => {
			const reader = new FileReader();

			reader.onload = () => resolve(String(reader.result));
			reader.onerror = () => reject(reader.error ?? new Error('Failed to read the image'));
			reader.readAsDataURL(file);
		});
	}

	async function handleGenerate() {
		if (!canSubmit || isPreparing) return;

		isPreparing = true;

		try {
			const options: GenerateImageOptions = {
				count: generateCount,
				keepTokens: resolvedTask !== 'dense' && keepTokens,
				task: resolvedTask
			};

			if (resolvedTask !== 'dense') {
				const parsedSeed = parseNumber(seed);
				const parsedWidth = parseNumber(width);
				const parsedHeight = parseNumber(height);

				if (parsedSeed !== undefined) options.seed = parsedSeed;

				if (parsedWidth !== undefined) options.width = parsedWidth;

				if (parsedHeight !== undefined) options.height = parsedHeight;
			}

			if (resolvedTask === 'image_to_image') {
				options.i2iTask = i2iTask;

				if (showCaption && caption.trim()) options.caption = caption.trim();
			}

			if (usesSource) {
				if (!selectedSource) return;

				const dataUrl =
					selectedSource.dataUrl ??
					(selectedSource.file ? await readFileDataUrl(selectedSource.file) : undefined);

				if (!dataUrl) return;

				options.imageB64 = dataUrl;
				options.sourceName = selectedSource.name;
			}

			count = String(generateCount);
			open = false;
			onGenerateImage?.(options);
		} catch (error) {
			console.error('Failed to prepare the image generation request:', error);
		} finally {
			isPreparing = false;
		}
	}
</script>

<Popover.Root bind:open>
	<Popover.Trigger disabled={optionsDisabled}>
		{#snippet child({ props })}
			<button
				{...props}
				aria-label={`Image generation options: ${TASK_LABELS[task]}`}
				class="inline-flex h-8 cursor-pointer items-center gap-1 rounded-sm bg-background px-2 text-caption shadow-(--elevation-key) transition hover:bg-muted-foreground/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60 max-md:h-9 max-md:px-2 dark:bg-muted-foreground/15 dark:text-secondary-foreground"
				disabled={optionsDisabled}
				title={`Image generation options: ${TASK_LABELS[task]}`}
				type="button"
			>
				<Images class="size-icon-sm shrink-0" />

				<span class="hidden sm:inline">{TASK_TRIGGER_LABELS[task]}</span>

				<ChevronDown class="h-3 w-3.5 shrink-0" />
			</button>
		{/snippet}
	</Popover.Trigger>

	<Popover.Content
		align="end"
		aria-label="Image generation options"
		class="w-80 rounded-xl p-3"
		role="dialog"
		side="top"
		sideOffset={8}
	>
		<div class="flex flex-col gap-3">
			<div class="flex flex-col gap-0.5">
				<h2 class="text-body-sm font-medium">Image generation</h2>

				<p class="text-caption text-muted-foreground">
					Uses the message text as the prompt, or an attached image for image-to-image or dense
					prediction.
				</p>
			</div>

			<div class="flex flex-col gap-1.5">
				<span class="text-caption text-muted-foreground">Task</span>

				<Select.Root
					onValueChange={(value) => value && handleTaskChange(value)}
					type="single"
					value={task}
				>
					<Select.Trigger aria-label="Image generation task" class="w-full" size="sm">
						{TASK_LABELS[task]}
					</Select.Trigger>

					<Select.Content>
						{#each TASK_OPTIONS as option (option)}
							<Select.Item label={TASK_LABELS[option]} value={option}>
								{TASK_LABELS[option]}
							</Select.Item>
						{/each}
					</Select.Content>
				</Select.Root>
			</div>

			{#if usesSource}
				<div class="flex flex-col gap-1.5">
					<span class="text-caption text-muted-foreground">Source image</span>

					{#if sourceOptions.length > 0}
						<Select.Root
							onValueChange={(value) => value && (sourceKey = value)}
							type="single"
							value={selectedSource?.key ?? ''}
						>
							<Select.Trigger aria-label="Source image" class="w-full" size="sm">
								<span class="truncate">{selectedSource?.label ?? 'Pick an image'}</span>
							</Select.Trigger>

							<Select.Content>
								{#each sourceOptions as option (option.key)}
									<Select.Item label={option.label} value={option.key}>
										<span class="truncate">{option.label}</span>
									</Select.Item>
								{/each}
							</Select.Content>
						</Select.Root>
					{:else}
						<p class="text-caption text-destructive">Attach or generate an image first.</p>
					{/if}
				</div>
			{/if}

			{#if task === 'image_to_image'}
				<div class="flex flex-col gap-1.5">
					<span class="text-caption text-muted-foreground">Edit</span>

					<Select.Root
						onValueChange={(value) => value && (i2iTask = value as GenerateImageI2ITask)}
						type="single"
						value={i2iTask}
					>
						<Select.Trigger aria-label="Image-to-image edit" class="w-full" size="sm">
							{I2I_TASK_LABELS[i2iTask]}
						</Select.Trigger>

						<Select.Content>
							{#each GENERATE_IMAGE_I2I_TASKS as option (option)}
								<Select.Item label={I2I_TASK_LABELS[option]} value={option}>
									{I2I_TASK_LABELS[option]}
								</Select.Item>
							{/each}
						</Select.Content>
					</Select.Root>
				</div>
			{/if}

			{#if showCaption}
				<div class="flex flex-col gap-1.5">
					<span class="text-caption text-muted-foreground">Caption (optional)</span>

					<Input
						bind:value={caption}
						aria-label="Caption"
						class="h-8 text-body-sm"
						placeholder="Defaults to the message text"
					/>
				</div>

				<label
					class="flex cursor-not-allowed items-start gap-2 opacity-70"
					for="generate-image-from-photo"
					title="The native engine has no external HED / Depth annotator; send a prepared edge or depth map instead."
				>
					<Checkbox checked={false} class="mt-0.5" disabled id="generate-image-from-photo" />

					<span class="flex flex-col gap-0.5">
						<span class="text-body-sm">Source is a normal photo (from_photo)</span>

						<span class="text-caption text-muted-foreground">
							Not supported natively: needs an external edge/depth annotator. Use a prepared edge or
							depth map instead.
						</span>
					</span>
				</label>
			{/if}

			{#if task !== 'dense'}
				<div class="grid grid-cols-3 gap-2">
					<label class="flex flex-col gap-1">
						<span class="text-caption text-muted-foreground">Seed</span>

						<Input
							bind:value={seed}
							class="h-8 text-body-sm"
							inputmode="numeric"
							placeholder="Random"
							type="text"
						/>
					</label>

					<label class="flex flex-col gap-1">
						<span class="text-caption text-muted-foreground">Width</span>

						<Input
							bind:value={width}
							class="h-8 text-body-sm"
							inputmode="numeric"
							placeholder="512"
							type="text"
						/>
					</label>

					<label class="flex flex-col gap-1">
						<span class="text-caption text-muted-foreground">Height</span>

						<Input
							bind:value={height}
							class="h-8 text-body-sm"
							inputmode="numeric"
							placeholder="512"
							type="text"
						/>
					</label>
				</div>

				<label
					class="flex cursor-pointer items-start gap-2 rounded-md border border-border/50 p-2"
					for="generate-image-keep-tokens"
				>
					<Checkbox bind:checked={keepTokens} class="mt-0.5" id="generate-image-keep-tokens" />

					<span class="flex flex-col gap-0.5">
						<span class="text-body-sm">Keep generated tokens in KV cache</span>

						<span class="text-caption text-muted-foreground">
							On: Jeveration keeps its KV tokens and chat receives the image (vision tokens cached
							in KV) so it can refer to it. Off: reference only, saves VRAM.
						</span>
					</span>
				</label>
			{/if}
		</div>
	</Popover.Content>
</Popover.Root>

<div class="flex items-center gap-1">
	<Input
		bind:value={count}
		aria-label="Number of images"
		class="h-8 w-11 px-1 text-center text-body-sm max-md:h-9 max-md:w-10"
		disabled={disabled || isGenerating || resolvedTask === 'dense' || isPreparing}
		inputmode="numeric"
		max={GENERATE_IMAGE_COUNT_MAX}
		min={1}
		onblur={normalizeCount}
		oninput={(event) => handleCountInput((event.currentTarget as HTMLInputElement).value)}
		onkeydown={handleCountKeydown}
		placeholder="1"
		title={resolvedTask === 'dense'
			? 'Dense prediction returns 3 maps for one image'
			: `Number of images (1-${GENERATE_IMAGE_COUNT_MAX})`}
		type="text"
	/>

	<Button
		aria-label={generateLabel}
		class="group size-8 rounded-full p-0 max-md:size-9"
		disabled={!canSubmit}
		onclick={() => void handleGenerate()}
		title={generateLabel}
		type="button"
		variant="secondary"
	>
		<ImagePlus class={ICON_CLASS_DEFAULT} />
	</Button>
</div>
