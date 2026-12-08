window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-photo]').forEach((image) => {
        const frame = image.closest('.photo-frame');

        const updateImageState = () => {
            const hasImage = image.complete && image.naturalWidth > 0;
            frame?.classList.toggle('has-image', hasImage);
        };

        image.addEventListener('load', updateImageState);
        image.addEventListener('error', updateImageState);
        updateImageState();
    });
});
