# Evidencia tovaru podľa čiarových kódov

Aplikácia používa webovú kameru a ZXing-C++ na rozpoznávanie lineárnych čiarových kódov, MediaPipe na rozpoznávanie gest, Tkinter na používateľské rozhranie a SQLite na ukladanie tovaru. Podporované sú bežné lineárne formáty vrátane EAN/UPC, Code 128, Code 39 a ITF. QR kódy a iné dvojrozmerné kódy sa neskenujú.

## Inštalácia a spustenie v prostredí Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Ak chcete použiť inú kameru alebo súbor databázy:

```powershell
python app.py --camera 1 --database inventory.db
```

Model MediaPipe `hand_landmarker.task` sa pri prvom spustení stiahne automaticky. Na jeho stiahnutie je potrebné internetové pripojenie. Databáza `inventory.db` sa vytvorí vedľa aplikácie.

## Ovládanie

- Pri spustení je skenovanie zapnuté a rozpoznávanie gest vypnuté.
- Tlačidlo „Zapnúť ovládanie gestami“ pozastaví skener a prepne kameru na rozpoznávanie gest.
- V režime gest otvorená dlaň obnoví skenovanie, päsť prepne skener do pozastaveného režimu, palec hore pridá posledný naskenovaný kus a palec dole odoberie jeden kus.
- Tlačidlo „Späť na skenovanie“ manuálne zapne skener.
- Po rozpoznaní sa kód zobrazí v poli. Zadajte názov a kliknite na tlačidlo pridania alebo použite gesto „palec hore“.

Nový kód je najskôr potrebné manuálne pridať spolu s názvom. Opätovné naskenovanie už uloženého kódu automaticky zvýši množstvo o jeden kus, ale až keď sa kód aspoň sekundu nenachádza v zábere. Tým sa zabráni opakovanému započítaniu toho istého kusu počas jedného skenovania. Gesto „palec dole“ zníži množstvo posledného tovaru o jeden kus; záznam sa z databázy odstráni až pri nulovom množstve.

## Tabuľka databázy

`products`: čiarový kód (jedinečný kľúč), názov, množstvo a čas poslednej aktualizácie.
