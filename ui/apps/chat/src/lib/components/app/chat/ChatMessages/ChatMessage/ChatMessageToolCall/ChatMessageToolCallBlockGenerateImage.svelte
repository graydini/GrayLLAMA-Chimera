<script lang="ts">
	import ToolCallBlock from './ToolCallBlock.svelte';
	import ToolCallTitle from './ToolCallTitle.svelte';
	import { ChatAttachmentsGalleryImage } from '#lib/components/app/index.ts';
	import { AttachmentType } from '#lib/enums/index.ts';
	import type {
		AgenticSection,
		DatabaseMessageExtra,
		DatabaseMessageExtraImageFile
	} from '#lib/types/index.ts';

	interface Props {
		section: AgenticSection;
		open: boolean;
		isStreaming: boolean;
		attachments?: DatabaseMessageExtra[];
		onToggle?: () => void;
	}

	let { attachments, isStreaming, onToggle, open, section }: Props = $props();

	const image = $derived(
		attachments?.find(
			(e): e is DatabaseMessageExtraImageFile => e.type === AttachmentType.IMAGE
		) ?? null
	);
</script>

<ToolCallBlock {isStreaming} meta={null} {onToggle} {open} {section}>
	{#snippet titleSnippet(phrase)}
		<ToolCallTitle
			label={phrase.label}
			target={phrase.target && phrase.quoted ? `'${phrase.target}'` : phrase.target}
		/>
	{/snippet}

	{#snippet children(_meta, ctx)}
		{#if image}
			<div class="mt-2">
				<ChatAttachmentsGalleryImage
					imageClass="max-h-[60vh] max-w-full rounded-lg object-contain"
					name="generated-image.png"
					{image}
				/>
			</div>
		{:else if ctx.isPending}
			<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
				Waiting for image...
			</div>
		{:else}
			<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
				No image returned
			</div>
		{/if}
	{/snippet}
</ToolCallBlock>
