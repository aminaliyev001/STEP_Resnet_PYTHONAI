import os
from django.conf import settings
from django.shortcuts import render
from .forms import ImageUploadForm
from .ml.model_loader import ImageNetAnimalClassifier

# Modeli yalnız bir dəfə initialize edirik (server start olanda)
classifier = ImageNetAnimalClassifier()

def upload_view(request):
    form = ImageUploadForm()
    results = None
    image_url = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data["image"]
            # media folder-ə yaz
            save_path = os.path.join(settings.MEDIA_ROOT, image.name)
            os.makedirs(settings.MEDIA_ROOT, exist_ok=True)

            with open(save_path, "wb+") as f:
                for chunk in image.chunks():
                    f.write(chunk)

            image_url = settings.MEDIA_URL + image.name

            # Modeldən proqnoz al
            results = classifier.predict(save_path, topk=5)
            # results: [(label, prob%), (label2, prob2%), ...]

    context = {
        "form": form,
        "results": results,
        "image_url": image_url,
    }
    return render(request, "classify/upload.html", context)


