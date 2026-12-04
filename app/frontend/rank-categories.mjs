export async function rankCategories(message, definitions, language, request = fetch) {
    const premise = message.trim();
    if (!premise) throw new Error('Enter a message to classify.');

    const categories = definitions.split('\n').map(line => line.trim()).filter(Boolean).map(line => {
        const colon = line.indexOf(':');
        const name = colon < 0 ? line : line.slice(0, colon).trim();
        const hypothesis = colon < 0 ? line : line.slice(colon + 1).trim();
        if (!name || !hypothesis) throw new Error('Give each category a name and description.');
        return { name, hypothesis };
    });
    if (categories.length < 2) throw new Error('Enter at least two categories.');
    if (new Set(categories.map(item => item.name.toLowerCase())).size !== categories.length) {
        throw new Error('Use a different name for each category.');
    }

    const ranked = [];
    for (const { name, hypothesis } of categories) {
        const response = await request('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ premise, hypothesis, language }),
        });
        if (!response.ok) throw new Error(`Prediction failed (HTTP ${response.status}). Please retry.`);
        const data = await response.json();
        const score = data.probabilities?.entailment;
        if (!Number.isFinite(score) || score < 0 || score > 1) {
            throw new Error('The model did not return a valid entailment score.');
        }
        ranked.push({ name, score });
    }
    return ranked.sort((a, b) => b.score - a.score);
}
