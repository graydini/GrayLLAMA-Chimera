<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { ImagePlus } from '@lucide/svelte';
	import {
		GENERATE_IMAGE_I2I_TASKS,
		GENERATE_IMAGE_TASKS,
		ICON_CLASS_DEFAULT,
		type GenerateImageI2ITask,
		type GenerateImageTask
	} from '#lib/constants/index.ts';
	import { AttachmentType } from '#lib/enums/index.ts';
	import type { GenerateImageOptions } from '#lib/services/index.ts';
	import { conversationsStore } from '#lib/stores/index.ts';
	import type { ChatUploadedFile } from '#lib/types/index.ts';

	interface Props {
		canGenerateImage?: boolean;
		disabled?: boolean;
		hasPrompt?: boolean;
		uploadedFiles?: ChatUploadedFile[];
		onGenerateImage?: (options?: GenerateImageOptions) => void;
	}

	let {
		canGenerateImage = false,
		disabled = false,
		hasPrompt = true,
		uploadedFiles = [],
		onGenerateImage
	}: Props = $props();

	const TASK_LABELS: Record<GenerateImageTask | 'auto', string> = {
		auto: 'Auto (from prompt or image)',
		dense: 'Dense prediction (seg / depth / normal)',
		image_to_image: 'Image to image (edit)',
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
	let resolvedTask = $derived.by((): GenerateImageTask =>
		task === 'auto' ? (usesSource ? 'image_to_image' : 'text_to_image') : task
	);
	let showCaption = $derived(
		task === 'image_to_image' && (i2iTask === 'hed' || i2iTask === 'depth')
	);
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
	<Popover.Trigger disabled={disabled || !canGenerateImage}>
		{#snippet child({ props })}
			<Button
				{...props}
				class="group size-8 rounded-full p-0 max-md:size-9"
				disabled={disabled || !canGenerateImage}
				title="Generate image"
				type="button"
				variant="secondary"
			>
				<span class="sr-only">Generate image</span>

				<ImagePlus class={ICON_CLASS_DEFAULT} />
			</Button>
		{/snippet}
	</Popover.Trigger>

	<Popover.Content
		align="end"
		aria-label="Generate image"
		class="w-80 rounded-xl p-3"
		role="dialog"
		side="top"
		sideOffset={8}
	>
		<div class="flex flex-col gap-3">
			<div class="flex flex-col gap-0.5">
				<h2 class="text-body-sm font-medium">Generate image</h2>
				<p class="text-caption text-muted-foreground">
					Uses the message text as the prompt, or an attached image for image-to-image or
					dense prediction.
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
						<p class="text-caption text-destructive">
							Attach or generate an image first.
						</p>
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
						aria-label="Caption"
						class="h-8 text-body-sm"
						placeholder="Defaults to the message text"
						bind:value={caption}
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
							Not supported natively: needs an external edge/depth annotator. Use a prepared
							edge or depth map instead.
						</span>
					</span>
				</label>
			{/if}

			{#if task !== 'dense'}
				<div class="grid grid-cols-3 gap-2">
					<label class="flex flex-col gap-1">
						<span class="text-caption text-muted-foreground">Seed</span>

						<Input
							class="h-8 text-body-sm"
							inputmode="numeric"
							placeholder="Random"
							type="text"
							bind:value={seed}
						/>
					</label>

					<label class="flex flex-col gap-1">
						<span class="text-caption text-muted-foreground">Width</span>

						<Input
							class="h-8 text-body-sm"
							inputmode="numeric"
							placeholder="512"
							type="text"
							bind:value={width}
						/>
					</label>

					<label class="flex flex-col gap-1">
						<span class="text-caption text-muted-foreground">Height</span>

						<Input
							class="h-8 text-body-sm"
							inputmode="numeric"
							placeholder="512"
							type="text"
							bind:value={height}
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
							On: Jeveration keeps its KV tokens and chat receives the image (vision tokens
							cached in KV) so it can refer to it. Off: reference only, saves VRAM.
						</span>
					</span>
				</label>
			{/if}

			<Button
				class="w-full"
				disabled={!canSubmit}
				onclick={() => void handleGenerate()}
				type="button"
			>
				{isPreparing ? 'Preparing image...' : 'Generate'}
			</Button>
		</div>
	</Popover.Content>
</Popover.Root>
