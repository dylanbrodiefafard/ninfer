// CPU-only projection of saved Pi v3 sessions. Never instantiate an agent or provider client.
import { readFileSync, writeSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

function readSession(path) {
    const lines = readFileSync(path, "utf8").split("\n");
    const rows = lines.flatMap((line, i) => {
        if (!line.trim()) return [];
        try {
            return [JSON.parse(line)];
        } catch (error) {
            // The owner may have copied a session while Pi was appending its last record.
            if (i === lines.length - 1 && error instanceof SyntaxError) return [];
            throw error;
        }
    });
    if (rows.shift()?.version !== 3) throw new Error("unsupported session");
    const seen = new Set();
    for (const row of rows) {
        if (!row.id || seen.has(row.id) || (row.parentId != null && !seen.has(row.parentId))) {
            throw new Error("invalid session tree");
        }
        seen.add(row.id);
    }
    return rows;
}

// Write synchronously: one day of hydrated turns overflows the asynchronous stdout queue.
function emit(row) {
    const bytes = Buffer.from(`${JSON.stringify(row)}\n`);
    for (let done = 0; done < bytes.length;) done += writeSync(1, bytes, done);
}

function instructionHash(messages) {
    const head = messages[0];
    if (!["system", "developer"].includes(head?.role)) return null;
    let hash = 14695981039346656037n;
    for (const byte of Buffer.from(head.content, "utf8")) {
        hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 1099511628211n);
    }
    return hash.toString(16).padStart(16, "0");
}

async function main() {
    const { files, lo, hi, responseIds, selected, compat } = JSON.parse(readFileSync(0, "utf8"));
    const savedIds = new Set(responseIds);
    const load = (path) => import(pathToFileURL(join(process.argv[2], path)).href);
    const { buildSessionContext } = await load("pi-coding-agent/dist/core/session-manager.js");
    const { convertToLlm } = await load("pi-coding-agent/dist/core/messages.js");
    const { convertMessages } = await load("pi-ai/dist/api/openai-completions.js");
    const { getCurrentTools } = await load("pi-ai/dist/utils/transcript.js");
    const { getJsonSchemaToolParameters, resolveJsonSchemaStrictSampling } = await load(
        "pi-ai/dist/api/constrained-sampling.js",
    );
    for (const [file, path] of files) {
        try {
            const entries = readSession(path);
            const byId = new Map(entries.map((entry) => [entry.id, entry]));
            for (const entry of entries) {
                const assistant = entry.type === "message" ? entry.message : null;
                if (assistant?.role !== "assistant" || assistant.api !== "openai-completions") continue;
                const timestamp = assistant.timestamp;
                if (selected ? !selected[file]?.includes(entry.id) :
                    !savedIds.has(assistant.responseId) && !(lo <= timestamp && timestamp <= hi)) continue;
                const identity = { file, entry: entry.id, timestamp, response_id: assistant.responseId };
                try {
                    const context = entry.parentId == null ? { messages: [] } :
                        buildSessionContext(entries, entry.parentId, byId);
                    const history = convertToLlm(context.messages);
                    const model = {
                        provider: assistant.provider, api: assistant.api, id: assistant.model,
                        input: ["text"], reasoning: true,
                    };
                    const messages = convertMessages(model, { messages: history }, compat);
                    const tools = getCurrentTools(history).map((tool) => {
                        const strict = resolveJsonSchemaStrictSampling(tool, compat.supportsStrictMode !== false);
                        return { type: "function", function: {
                            name: tool.name, description: tool.description,
                            parameters: getJsonSchemaToolParameters(tool, strict),
                            ...(compat.supportsStrictMode !== false && { strict: strict ?? false }),
                        } };
                    });
                    emit({
                        ...identity, count: messages.length, system_hash: instructionHash(messages),
                        tool_names: tools.map((tool) => tool.function.name),
                        ...(selected && { messages, tools, assistant }),
                    });
                } catch {
                    emit({ ...identity, projection_failed: true });
                }
            }
        } catch {
            emit({ file, invalid_session: true });
        }
    }
}

main().catch(() => {
    process.stderr.write("Pi session projection failed; check the Pi package and Node version.\n");
    process.exitCode = 1;
});
