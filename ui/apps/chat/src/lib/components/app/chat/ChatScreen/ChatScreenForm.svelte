<script lang="ts">
	import { ChatForm } from '#lib/components/app/index.ts';
	import { SYSTEM_MESSAGE_PLACEHOLDER } from '#lib/constants/index.ts';
	import { MessageRole } from '#lib/enums/index.ts';
	import { useDraftMessages } from '#lib/hooks/use-draft-messages.svelte.ts';
	import {
		isGenerateImageRequestValid,
		type GenerateImageOptions,
		type GenerateSvgOptions,
		type GenerateThreejsOptions
	} from '#lib/services/index.ts';
	import {
		chatStore,
		conversationsStore,
		deviceStore,
		serverStore,
		settingsStore
	} from '#lib/stores/index.ts';
	import type { ChatUploadedFile, DatabaseMessageExtra } from '#lib/types/index.ts';
	import { hapticTap, shouldTypeToFocus } from '#lib/utils/index.ts';
	import { afterNavigate } from '$app/navigation';
	import { page } from '$app/state';
	import { onMount, tick, untrack } from 'svelte';

	interface Props {
		class?: string;
		disabled?: boolean;
		/** An attachment is on its way (a mentioned file being read): sending waits for it. */
		isAttaching?: boolean;
		isLoading?: boolean;
		onFileRemove?: (fileId: string) => void;
		onFileMention?: (path: string) => void;
		onFileUpload?: (files: File[]) => void;
	onGenerateImage?: (prompt: string, options?: GenerateImageOptions) => Promise<boolean>;
	onGenerateThreejs?: (prompt: string, options?: GenerateThreejsOptions) => Promise<boolean>;
	onGenerateSvg?: (prompt: string, options?: GenerateSvgOptions) => Promise<boolean>;
	/** The message being written, on each change. Not the system message edited in its place. */
	onMessageChange?: (message: string) => void;
	onSend?: (
		message: string,
		files?: ChatUploadedFile[],
		attachments?: DatabaseMessageExtra[]
	) => Promise<boolean>;
		onStop?: () => void;
		uploadedFiles?: ChatUploadedFile[];
	}

	let {
		class: className,
		disabled = false,
		isAttaching = false,
		isLoading = false,
		onFileMention,
		onFileRemove,
		onFileUpload,
		onGenerateImage,
		onGenerateThreejs,
		onGenerateSvg,
		onMessageChange,
		onSend,
		onStop,
		uploadedFiles = $bindable([])
	}: Props = $props();

	let chatFormRef: ChatForm | undefined = $state(undefined);

	let formWrapperEl: HTMLDivElement | undefined = $state();
	let chatId = $derived(page.params.id as string | undefined);

	$effect(() => {
		if (!formWrapperEl) return;

		const formEl = formWrapperEl.querySelector('form') as HTMLElement | null;

		if (!formEl) return;

		// Every write restyles the whole conversation, so it happens only when the rounded height
		// changes, on the chat screen around the last assistant message that reads it, and in the
		// next frame: written from this observer, the stick-to-bottom's observer reading the page
		// height right after would force that restyle and a layout on the spot
		const heightTarget = formEl.closest<HTMLElement>('.chat-screen') ?? document.documentElement;

		let heightFrame: number | null = null;
		let lastFormHeight = -1;

		const updateHeight = () => {
			heightFrame = null;

			const height = Math.round(formEl.getBoundingClientRect().height);

			if (height === lastFormHeight) return;

			lastFormHeight = height;
			heightTarget.style.setProperty('--chat-form-height', `${height}px`);
		};

		updateHeight();

		const resizeObserver = new ResizeObserver(() => {
			heightFrame ??= requestAnimationFrame(updateHeight);
		});

		resizeObserver.observe(formEl);

		return () => {
			resizeObserver.disconnect();

			if (heightFrame !== null) cancelAnimationFrame(heightFrame);

			heightTarget.style.removeProperty('--chat-form-height');
		};
	});
	$effect(() => {
		const text = message;

		if (!isSystemMode) untrack(() => onMessageChange?.(text));
	});

	let hasLoadingAttachments = $derived(isAttaching || uploadedFiles.some((f) => f.isLoading));
	let message = $state('');
	// attachments already processed for sending, e.g. those of a queued message handed back
	let attachments = $state<DatabaseMessageExtra[]>([]);
	let previousIsLoading = $derived(isLoading);

	let isSystemMode = $state(false);
	let stashedDraft = $state<{ files: ChatUploadedFile[]; message: string } | null>(null);

	const { clearDraft } = useDraftMessages({
		getAttachments: () => attachments,
		getChatId: () => chatId,
		getFiles: () => (isSystemMode ? (stashedDraft?.files ?? []) : uploadedFiles),
		getMessage: () => (isSystemMode ? (stashedDraft?.message ?? '') : message),
		setAttachments: (a) => (attachments = a),
		setFiles: (f) => (uploadedFiles = f),
		setMessage: (m) => (message = m)
	});

	function handleFilesAdd(files: File[]) {
		onFileUpload?.(files);
	}

	async function handleGenerateImage(options?: GenerateImageOptions) {
		const prompt = message.trim();

		if (!isGenerateImageRequestValid(prompt, options) || disabled || hasLoadingAttachments || isLoading)
			return false;

		if (!chatFormRef?.checkModelSelected()) return false;

		const files = [...uploadedFiles];
		message = '';
		uploadedFiles = [];
		clearDraft();

		const success = await onGenerateImage?.(prompt, options);

		if (!success) {
			message = prompt;
			uploadedFiles = files;
			await tick();
		}

		return success;
	}

	async function uploadedTextPrompt(): Promise<string> {
		const parts: string[] = [];

		for (const file of uploadedFiles) {
			if (file.isLoading) continue;

			let text = file.textContent?.trim();

			if (file.file && (file.type.startsWith('text/') || /^application\/(json|xml)$/i.test(file.type))) {
				try {
					text = (await file.file.text()).trim();
				} catch {
					// use textContent when the file cannot be read again
				}
			}

			if (text) parts.push(text);
		}

		return parts.join('\n\n').trim();
	}

	function conversationPrompt(): string {
		const lines: string[] = [];

		for (const msg of conversationsStore.activeMessages) {
			if (msg.role === MessageRole.SYSTEM) continue;

			let content = (msg.content ?? '').trim().replace(/```[\s\S]*?```/g, ' ').replace(/\s+/g, ' ').trim();

			if (content) lines.push(`${msg.role}: ${content.slice(0, 800)}`);
		}

		const prompt = lines.join('\n').trim();

		return prompt.length > 4000 ? prompt.slice(-4000) : prompt;
	}

	function readFileDataUrl(file: File): Promise<string> {
		return new Promise((resolve, reject) => {
			const reader = new FileReader();

			reader.onload = () => resolve(String(reader.result));
			reader.onerror = () => reject(reader.error ?? new Error('Failed to read the image'));
			reader.readAsDataURL(file);
		});
	}

	function downscaleImageDataUrl(dataUrl: string, maxSide = 448): Promise<string> {
		return new Promise((resolve) => {
			const img = new Image();

			img.onload = () => {
				const w0 = img.naturalWidth || img.width;
				const h0 = img.naturalHeight || img.height;
				const scale = Math.min(1, maxSide / Math.max(w0, h0, 1));
				const w = Math.max(1, Math.round(w0 * scale));
				const h = Math.max(1, Math.round(h0 * scale));
				const canvas = document.createElement('canvas');

				canvas.width = w;
				canvas.height = h;

				const ctx = canvas.getContext('2d');

				if (!ctx) {
					resolve(dataUrl);

					return;
				}

				ctx.drawImage(img, 0, 0, w, h);
				resolve(canvas.toDataURL('image/jpeg', 0.9));
			};
			img.onerror = () => resolve(dataUrl);
			img.src = dataUrl;
		});
	}

	async function findImagePrompt(): Promise<string | undefined> {
		for (const file of uploadedFiles) {
			if (file.isLoading || !file.type.startsWith('image/')) continue;

			try {
				const dataUrl = file.preview ?? (await readFileDataUrl(file.file));

				return await downscaleImageDataUrl(dataUrl);
			} catch {
				// try the next source
			}
		}

		return undefined;
	}

	async function prepareGeneratorInput(): Promise<{
		prompt: string;
		options: GenerateThreejsOptions;
		originalMessage: string;
		originalFiles: ChatUploadedFile[];
	} | null> {
		const originalMessage = message;
		const originalFiles = [...uploadedFiles];
		const typed = message.trim();
		const pasted = await uploadedTextPrompt();
		const imageB64 = await findImagePrompt();
		let prompt = [typed, pasted].filter(Boolean).join('\n\n');
		let promptFromConversation = false;

		if (!prompt && !imageB64) {
			prompt = conversationPrompt();
			promptFromConversation = prompt.length > 0;
		}

		if (!prompt && !imageB64) return null;

		message = '';
		uploadedFiles = [];
		clearDraft();

		const options: GenerateThreejsOptions = {};

		if (imageB64) options.imageB64 = imageB64;

		if (promptFromConversation) options.promptFromConversation = true;

		return { prompt, options, originalMessage, originalFiles };
	}

	async function handleGenerateThreejs(count?: number) {
		if (disabled || hasLoadingAttachments || isLoading) return false;

		if (!chatFormRef?.checkModelSelected()) return false;

		const input = await prepareGeneratorInput();

		if (!input) return false;

		const success = await onGenerateThreejs?.(input.prompt, { ...input.options, count });

		if (!success) {
			message = input.originalMessage;
			uploadedFiles = input.originalFiles;
			await tick();
		}

		return success;
	}

	async function handleGenerateSvg(count?: number) {
		if (disabled || hasLoadingAttachments || isLoading) return false;

		if (!chatFormRef?.checkModelSelected()) return false;

		const input = await prepareGeneratorInput();

		if (!input) return false;

		const success = await onGenerateSvg?.(input.prompt, { ...input.options, count });

		if (!success) {
			message = input.originalMessage;
			uploadedFiles = input.originalFiles;
			await tick();
		}

		return success;
	}

	async function handleSubmit() {
		if (isSystemMode) return handleSystemSubmit();

		if (
			(!message.trim() && uploadedFiles.length === 0 && attachments.length === 0) ||
			disabled ||
			hasLoadingAttachments ||
			// typing is fine while the server connects, sending waits for it
			serverStore.isConnecting
		)
			return;

		if (!chatFormRef?.checkModelSelected()) return;

		// the message goes: a phone confirms it by feel. Before any await, so it still runs inside
		// the tap or keypress that sent it, which iOS needs to play the tick
		hapticTap();

		const messageToSend = message.trim();
		const filesToSend = [...uploadedFiles];
		const attachmentsToSend = [...attachments];

		message = '';
		uploadedFiles = [];
		attachments = [];
		clearDraft();

		// called in the same task: the page still sees the form as it was sent (expanded or not)
		const success = await onSend?.(messageToSend, filesToSend, attachmentsToSend);

		if (!success) {
			message = messageToSend;
			uploadedFiles = filesToSend;
			attachments = attachmentsToSend;
			await tick();
			chatFormRef?.expandForMessage();
		}
	}

	// The form itself turns into the system message editor, whether or not the conversation
	// shows its system message

	function handleSystemPromptClick() {
		const existing = conversationsStore.activeMessages.find((m) => m.role === MessageRole.SYSTEM);

		stashedDraft = { files: uploadedFiles, message };
		const current = conversationsStore.activeConversation
			? existing?.content
			: chatStore.pendingSystemMessage;

		message = current && current !== SYSTEM_MESSAGE_PLACEHOLDER ? current : '';
		uploadedFiles = [];
		isSystemMode = true;
		void tick().then(() => chatFormRef?.focus());
	}

	function exitSystemMode(restoreDraft: boolean) {
		isSystemMode = false;

		if (restoreDraft && stashedDraft) {
			message = stashedDraft.message;
			uploadedFiles = stashedDraft.files;
		}

		stashedDraft = null;
		void tick().then(() => chatFormRef?.focus());
	}

	async function handleSystemSubmit() {
		const content = message.trim();

		if (!content) return;

		const draft = stashedDraft ?? { files: [], message: '' };

		isSystemMode = false;
		stashedDraft = null;
		message = draft.message;
		uploadedFiles = draft.files;

		await chatStore.saveSystemPrompt(content);
	}

	function handleUploadedFileRemove(fileId: string) {
		onFileRemove?.(fileId);
	}

	export function openWorkingDirectoryPicker() {
		chatFormRef?.openWorkingDirectoryPicker();
	}

	// Auto-focus must not steal focus already claimed elsewhere (e.g. the system
	// message editor opened just before a navigation)
	function focusFormUnlessCaptured() {
		const active = document.activeElement;

		if (active instanceof HTMLTextAreaElement || active instanceof HTMLInputElement) return;

		chatFormRef?.focus();
	}

	// Typing while nothing takes text starts the message: focused during keydown, the
	// character the key types lands in the form
	function handleWindowKeydown(event: KeyboardEvent) {
		if (isSystemMode && event.key === 'Escape') {
			exitSystemMode(true);

			return;
		}

		if (disabled || deviceStore.isMobile || !shouldTypeToFocus(event)) return;

		chatFormRef?.focus();
	}

	onMount(() => {
		if (!deviceStore.isMobile) {
			setTimeout(focusFormUnlessCaptured, 100);
		}
	});

	afterNavigate((navigation) => {
		if (navigation?.from != null && !deviceStore.isMobile) {
			setTimeout(focusFormUnlessCaptured, 100);
		}
	});

	$effect(() => {
		if (previousIsLoading && !isLoading) {
			setTimeout(focusFormUnlessCaptured, 10);
		}

		previousIsLoading = isLoading;
	});
</script>

<svelte:window onkeydown={handleWindowKeydown} />

<div bind:this={formWrapperEl} class="chat-screen-form-wrapper">
	<ChatForm
		bind:this={chatFormRef}
		bind:uploadedFiles
		bind:value={message}
		attachments={isSystemMode ? [] : attachments}
		class="mx-auto max-w-3xl {className}"
		{disabled}
		expandable
		{isLoading}
		onAttachmentRemove={(index) => (attachments = attachments.filter((_, i) => i !== index))}
		onFileMention={isSystemMode ? undefined : onFileMention}
		onFilesAdd={handleFilesAdd}
		onGenerateImage={onGenerateImage ? handleGenerateImage : undefined}
		onGenerateThreejs={onGenerateThreejs ? handleGenerateThreejs : undefined}
		onGenerateSvg={onGenerateSvg ? handleGenerateSvg : undefined}
		{onStop}
		onSubmit={handleSubmit}
		onSystemModeExit={() => exitSystemMode(true)}
		onSystemPromptClick={handleSystemPromptClick}
		onUploadedFileRemove={handleUploadedFileRemove}
		placeholder={isSystemMode ? 'System message...' : undefined}
		showBackgroundTasks
		systemMode={isSystemMode}
	/>
</div>
