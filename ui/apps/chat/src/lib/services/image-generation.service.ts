/**
 * ImageGenerationService - browser executor for the generate_image tool
 *
 * Calls the server's native image generation endpoint with the active model
 * as the backbone and returns each image as a data URI line. The agentic store
 * lifts those lines into image attachments on the tool result message.
 *
 * Supports text-to-image, image-to-image (Jeveration source-decoder tasks with
 * the source image attached in the conversation) and dense prediction
 * (segmentation / depth / normals maps of an attached image).
 */

import { NEWLINE, GENERATE_IMAGE_I2I_TASKS } from '#lib/constants/index.ts';
import type { GenerateImageTask } from '#lib/constants/index.ts';
import type { ApiGenerateImageResponse } from '#lib/types/api.js';
import type { ToolExecutionResult } from '#lib/types/index.ts';
import { isAbortError } from '#lib/utils/abort.ts';
import { ChatService } from './chat.service';

/** Resolve a source_image reference (filename or "latest") to a base64 data URL. */
export type SourceImageResolver = (ref: string) => string | null;

function textParam(params: Record<string, unknown>, key: string): string {
	const value = params[key];
	return typeof value === 'string' ? value.trim() : '';
}

function numberParam(params: Record<string, unknown>, key: string): number | undefined {
	const value = params[key];
	if (value === undefined || value === null || value === '') return undefined;
	const n = typeof value === 'number' ? value : Number(value);
	return Number.isFinite(n) ? Math.trunc(n) : undefined;
}

function toDataUrl(b64: string): string {
	return b64.startsWith('data:') ? b64 : `data:image/png;base64,${b64}`;
}

function formatGenerationError(detail: string): string {
	const missing = detail.includes('download-jeveration.sh');
	return `Error: image generation failed: ${detail}${missing ? `${NEWLINE}Tell the user which Jeveration files are missing and offer to run scripts/download-jeveration.sh for them.` : ''}`;
}

export class ImageGenerationService {
	static async executeTool(
		params: Record<string, unknown>,
		model: string,
		signal?: AbortSignal,
		resolveSourceImage?: SourceImageResolver
	): Promise<ToolExecutionResult> {
		const prompt = textParam(params, 'prompt');
		const sourceRef = textParam(params, 'source_image');
		const taskParam = textParam(params, 'task').toLowerCase();
		const i2iTaskParam = textParam(params, 'i2i_task').toLowerCase();
		const wantsI2I = Boolean(sourceRef || i2iTaskParam || params.from_photo === true);
		const task: GenerateImageTask =
			taskParam === 'image_to_image' || taskParam === 'dense'
				? taskParam
				: taskParam === 'text_to_image'
					? 'text_to_image'
					: wantsI2I
						? 'image_to_image'
						: 'text_to_image';
		const seed = numberParam(params, 'seed');
		const width = numberParam(params, 'width');
		const height = numberParam(params, 'height');
		const keepTokens = params.keep_tokens === true;
		const keepNote = (kept: boolean) =>
			kept
				? `${NEWLINE}Image tokens kept in the KV cache.`
				: `${NEWLINE}Reference only: image tokens were not kept in the KV cache.`;

		if (task === 'text_to_image') {
			if (!prompt) {
				return { content: 'Error: missing "prompt" argument.', isError: true };
			}

			let result: ApiGenerateImageResponse;

			try {
				result = await ChatService.generateImage(prompt, model, signal, {
					task,
					keepTokens,
					seed,
					width,
					height
				});
			} catch (error) {
				if (isAbortError(error)) throw error;
				const detail = error instanceof Error ? error.message : String(error);
				return { content: formatGenerationError(detail), isError: true };
			}

			const image = result.images?.[0]?.b64;

			if (!image) {
				return { content: 'Error: image generation returned no image.', isError: true };
			}

			const kept = result.keep_tokens === true;

			return {
				content: `Generated image for prompt: ${prompt}${keepNote(kept)}${NEWLINE}${toDataUrl(image)}`,
				isError: false,
				referenceOnly: !kept
			};
		}

		if (!resolveSourceImage) {
			return {
				content: 'Error: no attached image is available for this request. Ask the user to attach an image first.',
				isError: true
			};
		}

		const sourceImage = resolveSourceImage(sourceRef || 'latest');

		if (!sourceImage) {
			return {
				content: sourceRef
					? `Error: no image named "${sourceRef}" was found in this conversation. Ask the user to attach the image first.`
					: 'Error: no attached image was found in this conversation. Ask the user to attach an image first.',
				isError: true
			};
		}

		if (task === 'image_to_image') {
			const i2iTask = (textParam(params, 'i2i_task') || 'hed').toLowerCase();

			if (!(GENERATE_IMAGE_I2I_TASKS as readonly string[]).includes(i2iTask)) {
				return {
					content: `Error: unknown i2i_task "${i2iTask}". Use one of: ${GENERATE_IMAGE_I2I_TASKS.join(', ')}.`,
					isError: true
				};
			}

			const caption = textParam(params, 'caption') || prompt;
			const fromPhoto = params.from_photo === true;
			let result: ApiGenerateImageResponse;

			try {
				result = await ChatService.generateImage(prompt, model, signal, {
					task,
					imageB64: sourceImage,
					i2iTask,
					caption,
					fromPhoto,
					keepTokens,
					seed,
					width,
					height
				});
			} catch (error) {
				if (isAbortError(error)) throw error;
				const detail = error instanceof Error ? error.message : String(error);
				return { content: formatGenerationError(detail), isError: true };
			}

			const image = result.images?.[0]?.b64;

			if (!image) {
				return { content: 'Error: image-to-image returned no image.', isError: true };
			}

			const described = caption ? ` for: ${caption}` : '';
			const kept = result.keep_tokens === true;

			return {
				content: `Generated image (${result.i2i_task ?? i2iTask} edit)${described}${keepNote(kept)}${NEWLINE}${toDataUrl(image)}`,
				isError: false,
				referenceOnly: !kept
			};
		}

		// dense prediction: 3 result maps
		let result: ApiGenerateImageResponse;

		try {
			result = await ChatService.generateImage(prompt, model, signal, {
				task: 'dense',
				imageB64: sourceImage,
				seed,
				width,
				height
			});
		} catch (error) {
			if (isAbortError(error)) throw error;
			const detail = error instanceof Error ? error.message : String(error);
			return { content: formatGenerationError(detail), isError: true };
		}

		const images = result.images ?? [];

		if (images.length === 0) {
			return { content: 'Error: dense prediction returned no images.', isError: true };
		}

		const lines = [`Dense prediction${result.note ? `: ${result.note}` : ''}`];

		for (const image of images) {
			if (!image.b64) continue;
			lines.push(`${image.label ?? 'Result'}:`, toDataUrl(image.b64));
		}

		return { content: lines.join(NEWLINE), isError: false, referenceOnly: true };
	}
}
