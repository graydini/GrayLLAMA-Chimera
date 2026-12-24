import { BuiltInTool, JsonSchemaType, ToolCallType } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

export const GENERATE_IMAGE_TOOL_NAME = BuiltInTool.BROWSER_GENERATE_IMAGE;

export const GENERATED_IMAGE_NAME_REGEX = /^generated-image-\d+\.png$/i;
export const GENERATED_IMAGE_SOURCE_REGEX = /^(?:https?:\/\/)?generated-image-(\d+)\.png$/i;

export const GENERATE_IMAGE_COUNT_MAX = 16;
export const GENERATE_IMAGE_TASKS = ['text_to_image', 'image_to_image', 'dense'] as const;
export const GENERATE_IMAGE_I2I_TASKS = [
	'hed',
	'depth',
	'colorize',
	'anime',
	'ghibli',
	'watercolor'
] as const;
export const GENERATE_IMAGE_DENSE_TASKS = ['seg', 'depth', 'normal'] as const;

export type GenerateImageTask = (typeof GENERATE_IMAGE_TASKS)[number];
export type GenerateImageI2ITask = (typeof GENERATE_IMAGE_I2I_TASKS)[number];

export function generatedImageName(index: number): string {
	return `generated-image-${index}.png`;
}

export function buildGenerateImageToolDefinition(): OpenAIToolDefinition {
	return {
		function: {
			description:
				'Generate a new image from a text prompt, edit an image the user attached (image-to-image), or run dense prediction (segmentation, depth, normals) on an attached image. The tool result names the saved image files (generated-image-N.png); include those filenames in markdown image links to show them in your reply. Set keep_tokens=true when the chat should see or discuss the generated image in later turns; leave it false (default) to keep only a reference and save VRAM. Use task "image_to_image" with source_image and i2i_task for edits: hed (soft edge map), depth (depth map), colorize (black-and-white photo), anime, ghibli or watercolor (style transfer). Use task "dense" with source_image for Segmentation, Depth and Normals maps of an attached picture.',
			name: GENERATE_IMAGE_TOOL_NAME,
			parameters: {
				properties: {
					prompt: {
						description:
							'Text description of the image to generate or the caption for the wanted image in an image-to-image edit',
						type: JsonSchemaType.STRING
					},
					source_image: {
						description:
							'Name of an image attached in this conversation (or a previous generated image such as generated-image-1.png), or "latest" for the most recent image. Use it for image_to_image and dense; if omitted the most recent attached image is used.',
						type: JsonSchemaType.STRING
					},
					task: {
						description:
							'text_to_image (default), image_to_image (edit an attached image), or dense (segmentation, depth and normals of an attached image)',
						enum: [...GENERATE_IMAGE_TASKS],
						type: JsonSchemaType.STRING
					},
					i2i_task: {
						description:
							'Image-to-image edit: hed, depth, colorize, anime, ghibli or watercolor (default hed)',
						enum: [...GENERATE_IMAGE_I2I_TASKS],
						type: JsonSchemaType.STRING
					},
					caption: {
						description:
							'Caption of the wanted image for hed and depth edits (defaults to prompt)',
						type: JsonSchemaType.STRING
					},
					from_photo: {
						description:
							'hed/depth only: the image is a normal photo and should be converted to an edge/depth map first. Not supported natively; send a prepared map instead.',
						type: JsonSchemaType.BOOLEAN
					},
					keep_tokens: {
						description:
							'Leave the generated image tokens in the KV cache so the chat can see and refer to the image (uses more context/VRAM). Default false: reference only, image tokens are not kept, which saves VRAM.',
						type: JsonSchemaType.BOOLEAN
					},
					seed: {
						description: 'Optional random seed for reproducible results',
						type: JsonSchemaType.NUMBER
					},
					width: {
						description: 'Optional output width in pixels (64-2048) for text_to_image or image_to_image',
						type: JsonSchemaType.NUMBER
					},
					height: {
						description: 'Optional output height in pixels (64-2048) for text_to_image or image_to_image',
						type: JsonSchemaType.NUMBER
					}
				},
				required: [],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	};
}
