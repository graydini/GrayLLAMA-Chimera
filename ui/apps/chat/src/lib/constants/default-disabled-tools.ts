import { BuiltInTool, ToolSource } from '#lib/enums/index.ts';

/**
 * Tools that stay available but start disabled: the model does not see them
 * unless the user turns them on for a chat or globally.
 */
export const DEFAULT_DISABLED_TOOL_KEYS = [
	`${ToolSource.BROWSER}:${BuiltInTool.BROWSER_GENERATE_IMAGE}`,
	`${ToolSource.BROWSER}:${BuiltInTool.BROWSER_GET_DATETIME}`,
	`${ToolSource.SERVER}:${BuiltInTool.SERVER_GET_INFO}`,
	`${ToolSource.BROWSER}:${BuiltInTool.SERVER_GET_INFO}`
] as const;

export function withDefaultDisabledTools(disabledTools: string[] = []): string[] {
	const result = [...disabledTools];

	for (const key of DEFAULT_DISABLED_TOOL_KEYS) {
		if (!result.includes(key)) result.push(key);
	}

	return result;
}
