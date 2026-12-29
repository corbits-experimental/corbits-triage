// Use the actual SDK checkout at the revision pinned by Cargo.toml.
import assert from "node:assert/strict";
const [sdk, file, blob] = process.argv.slice(2);
const { sqlite } = await import(sdk + "/packages/sdk/src/sqlite.ts");
using stores = sqlite(file);
const { lease, logStore, inbox, blobs } = stores;
const runId = "rust";
assert.equal((await lease.holder({runId})).executorId, "rust");
const [event] = await logStore.read({runId});
assert.equal(event.data.trigger.payload, "rust");
assert.equal((await inbox.pull({runId, max: 1}))[0].data.inputId, "rust");
const body = await blobs.get({runId, blob});
assert.equal(await new Response(body.bytes).text(), "rust");

const target = {runId: "typescript"};
assert.equal((await lease.acquire({...target, executorId: "typescript", ttlMs: 60000})).ok, true);
const {seq, ...start} = event;
start.data.trigger.payload = "typescript";
start.actor.executorId = "typescript";
assert.equal((await logStore.append({...target, expectedSeq: 0, lease: 1, events: [{...start, ...target}]})).ok, true);
const input = {kind: "input.message", data: {inputId: "typescript", message: {content:"typescript"}}};
assert.equal((await inbox.push({...target, input})).ok, true);
const put = await blobs.put({...target, bytes: new Blob(["typescript"]).stream()});
process.stdout.write(put.blob);
