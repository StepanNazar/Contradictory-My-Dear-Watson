import assert from 'node:assert/strict';
import test from 'node:test';
import { rankCategories } from '../app/frontend/rank-categories.mjs';

test('ranks custom categories by entailment and preserves independent scores', async () => {
    const calls = [];
    const scores = [0.65, 0.9];
    const request = async (url, options) => {
        assert.equal(url, '/predict');
        assert.equal(options.method, 'POST');
        calls.push(JSON.parse(options.body));
        return Response.json({ probabilities: { entailment: scores.shift() } });
    };
    const ranked = await rankCategories(' Merci ! ', 'Question: Une question.\n\nUn merci.', 'fr', request);
    assert.deepEqual(calls, ['Une question.', 'Un merci.'].map(hypothesis => ({
        premise: 'Merci !', hypothesis, language: 'fr',
    })));
    assert.deepEqual(ranked, [{ name: 'Un merci.', score: 0.9 }, { name: 'Question', score: 0.65 }]);
});

test('rejects invalid categories before inference and surfaces incomplete predictions', async () => {
    const unused = () => assert.fail('Unexpected inference request');
    await assert.rejects(rankCategories(' ', 'a\nb', 'en', unused), /message/);
    for (const definitions of ['only one', 'a\nA', 'valid\nempty:']) {
        await assert.rejects(rankCategories('hello', definitions, 'en', unused), /categor/i);
    }
    await assert.rejects(rankCategories('hello', 'a\nb', 'en', async () => new Response(null, { status: 503 })), /503/);
    await assert.rejects(rankCategories('hello', 'a\nb', 'en', async () => Response.json({})), /score/);
});
