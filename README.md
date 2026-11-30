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
- V režime gest zdvihnutý palec ľavej ruky pridá 5 kusov, zdvihnutý palec pravej ruky odoberie 5 kusov, zdvihnutý ukazovák ľavej ruky pridá 1 kus a zdvihnutý ukazovák pravej ruky odoberie 1 kus. Režimy sa prepínajú tlačidlom; otvorená dlaň sa ignoruje. Pred zmenou množstva vyberte tovar v tabuľke.
- Tlačidlo „Späť na skenovanie“ manuálne zapne skener.
- Po rozpoznaní sa kód zobrazí v poli. Zadajte názov a kliknite na tlačidlo „Pridať tovar do databázy“. Pole kódu aj názvu sa potom vyprázdni.
- Konkrétny tovar vyberte kliknutím v tabuľke. Tlačidlá +1, +5, -1 a -5 upravia množstvo vybraného tovaru.

Nový kód je najskôr potrebné manuálne pridať spolu s názvom. Opätovné naskenovanie tovaru ho automaticky nepridá; množstvo sa mení iba explicitne tlačidlami alebo gestami. Gestá menia množstvo iba vybraného tovaru v tabuľke.

Množstvo sa nezníži pod nulu. Ak by sa odobratím dosiahla nula, tovar sa odstráni z databázy.

## Tabuľka databázy

`products`: čiarový kód (jedinečný kľúč), názov, množstvo a čas poslednej aktualizácie.

## Štruktúra projektu

- `app.py` — vstupný bod aplikácie a spracovanie argumentov príkazového riadka.
- `inventory_window.py` — používateľské rozhranie, kamera a koordinácia skenovania.
- `inventory_database.py` — operácie s databázou SQLite.
- `barcode_scanner.py` — dekódovanie čiarových kódov a ochrana przed opakovaným skenom.
- `gesture_controls.py` — rozpoznávanie gest a filtrovanie krátkych chybných detekcií.
- `test_app.py` — automatické testy databázy, gest a dekódovania.

Spustenie testov:

```powershell
python -m unittest
```
