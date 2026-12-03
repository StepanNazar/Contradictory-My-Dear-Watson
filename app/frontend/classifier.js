import { rankCategories } from './rank-categories.mjs';

const form = document.getElementById('classifier-form');
const result = document.getElementById('classifier-result');
const language = document.getElementById('classifier-language');
for (const option of document.getElementById('lang-select').options) {
    language.add(option.cloneNode(true));
}

form.addEventListener('input', () => result.classList.add('hidden'));
form.addEventListener('submit', async event => {
    event.preventDefault();
    const message = document.getElementById('classifier-message').value;
    const categories = document.getElementById('classifier-categories').value;
    for (const field of form.elements) field.disabled = true;
    result.classList.remove('hidden');
    result.textContent = 'Comparing categories…';
    try {
        const ranked = await rankCategories(message, categories, language.value);
        const list = document.createElement('ol');
        for (const { name, score } of ranked) {
            const row = document.createElement('li');
            row.textContent = `${name} — ${(score * 100).toFixed(1)}%`;
            list.append(row);
        }
        result.textContent = 'Model support for each category, highest first. Each score is independent.';
        result.append(list);
    } catch (error) {
        result.textContent = error.message;
    } finally {
        for (const field of form.elements) field.disabled = false;
    }
});
