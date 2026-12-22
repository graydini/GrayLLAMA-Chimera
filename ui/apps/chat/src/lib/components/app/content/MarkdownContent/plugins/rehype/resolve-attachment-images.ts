import {
	GENERATED_IMAGE_NAME_REGEX,
	GENERATED_IMAGE_SOURCE_REGEX,
	generatedImageName
} from '#lib/constants/index.ts';
import { AttachmentType, UrlProtocol } from '#lib/enums/index.ts';
import type { DatabaseMessageExtra, DatabaseMessageExtraImageFile } from '#lib/types/database.js';
import type { Root as HastRoot } from 'hast';
import { visit } from 'unist-util-visit';

/**
 * Rehype plugin to resolve attachment image sources.
 * Converts attachment names (e.g., "mcp-attachment-xxx.png") to base64 data URLs.
 * Generated image references (e.g., "https://generated-image-1.png") resolve to
 * their named image, with an ordinal fallback for older chats whose calls all
 * saved generated-image-1.png.
 */
export function rehypeResolveAttachmentImages(options: { attachments?: DatabaseMessageExtra[] }) {
	const images =
		options.attachments?.filter(
			(a): a is DatabaseMessageExtraImageFile => a.type === AttachmentType.IMAGE
		) ?? [];
	const generatedImages = images.filter((a) => GENERATED_IMAGE_NAME_REGEX.test(a.name));

	return (tree: HastRoot) => {
		visit(tree, 'element', (node) => {
			if (node.tagName !== 'img' || !node.properties?.src) return;

			const src = String(node.properties.src);

			// Skip data URLs
			if (src.startsWith(UrlProtocol.DATA)) return;

			const generatedMatch = src.match(GENERATED_IMAGE_SOURCE_REGEX);

			if (generatedMatch) {
				const index = Number(generatedMatch[1]);
				const expectedName = generatedImageName(index);
				const attachment =
					generatedImages.find((a) => a.name.toLowerCase() === expectedName) ??
					generatedImages[index - 1];

				if (attachment?.base64Url) {
					node.properties.src = attachment.base64Url;
				}

				return;
			}

			// Skip external URLs; only generated-image placeholders resolve through them
			if (src.startsWith(UrlProtocol.HTTP) || src.startsWith(UrlProtocol.HTTPS)) return;

			// Find matching attachment
			const attachment = images.find((a) => a.name === src);

			// Replace with base64 URL if found
			if (attachment?.base64Url) {
				node.properties.src = attachment.base64Url;
			}
		});
	};
}
