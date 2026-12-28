/**
 * File validation utilities based on model modalities
 * Ensures only compatible file types are processed based on model capabilities
 */

import { FileTypeCategory } from '#lib/enums/index.ts';
import type { ModalityCapabilities } from '#lib/types/index.ts';
import { getFileTypeCategory } from '#lib/utils/index.ts';

/** Whether the model takes a file of this type: images, audio and video need its modality. */
export function isFileTypeSupportedByModel(
	mimeType: string | undefined,
	capabilities: ModalityCapabilities
): boolean {
	switch (mimeType ? getFileTypeCategory(mimeType) : null) {
		case FileTypeCategory.IMAGE:
			// Images are always accepted: Jeveration image tasks use the image as the
			// prompt/source and do not require a vision projector on the chat model.
			return true;

		case FileTypeCategory.AUDIO:
			return capabilities.hasAudio;
		case FileTypeCategory.VIDEO:
			return capabilities.hasVideo;
		default:
			return true;
	}
}

/**
 * Filter files based on model modalities and return supported/unsupported lists
 * @param files - Array of files to filter
 * @param capabilities - The modality capabilities to check against
 * @returns Object with supportedFiles and unsupportedFiles arrays
 */
export function filterFilesByModalities(
	files: File[],
	capabilities: ModalityCapabilities
): {
	supportedFiles: File[];
	unsupportedFiles: File[];
	modalityReasons: Record<string, string>;
} {
	const supportedFiles: File[] = [];
	const unsupportedFiles: File[] = [];
	const modalityReasons: Record<string, string> = {};
	const { hasAudio, hasVideo } = capabilities;

	for (const file of files) {
		const category = getFileTypeCategory(file.type);

		let isSupported = true;
		let reason = '';

		switch (category) {
			case FileTypeCategory.IMAGE:
				// Images are always accepted (normal chat or Jeveration source image).
				break;

			case FileTypeCategory.AUDIO:
				if (!hasAudio) {
					isSupported = false;
					reason = 'Audio files require an audio-capable model';
				}

				break;

			case FileTypeCategory.VIDEO:
				if (!hasVideo) {
					isSupported = false;
					reason = 'Video files require a video-capable model';
				}

				break;

			case FileTypeCategory.TEXT:
			case FileTypeCategory.PDF:
				// Always supported
				break;

			default:
				// For unknown types, check if it's a generally supported file type
				// This handles edge cases and maintains backward compatibility
				break;
		}

		if (isSupported) {
			supportedFiles.push(file);
		} else {
			unsupportedFiles.push(file);
			modalityReasons[file.name] = reason;
		}
	}

	return { modalityReasons, supportedFiles, unsupportedFiles };
}

/**
 * Generate a user-friendly error message for unsupported files
 * @param unsupportedFiles - Array of unsupported files
 * @param modalityReasons - Reasons why files are unsupported
 * @param capabilities - The modality capabilities to check against
 * @returns Formatted error message
 */
export function generateModalityErrorMessage(
	unsupportedFiles: File[],
	modalityReasons: Record<string, string>,
	capabilities: ModalityCapabilities
): string {
	if (unsupportedFiles.length === 0) return '';

	const { hasAudio, hasVideo } = capabilities;

	let message: string;

	if (unsupportedFiles.length === 1) {
		const file = unsupportedFiles[0];
		const reason = modalityReasons[file.name];

		message = `The file "${file.name}" cannot be uploaded: ${reason}.`;
	} else {
		const fileNames = unsupportedFiles.map((f) => f.name).join(', ');

		message = `The following files cannot be uploaded: ${fileNames}.`;
	}

	// Add helpful information about what is supported
	const supportedTypes: string[] = ['text files', 'PDFs', 'images'];

	if (hasAudio) supportedTypes.push('audio files');

	if (hasVideo) supportedTypes.push('video files');

	message += ` This model supports: ${supportedTypes.join(', ')}.`;

	return message;
}
