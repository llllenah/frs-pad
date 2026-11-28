# Вхід через Google

## Налаштування Google OAuth

1. Відкрийте [Google Auth Platform](https://console.cloud.google.com/auth/overview) і виберіть проєкт. Заповніть налаштування Branding і Audience. Якщо конфігурація вимагає тестових користувачів, додайте адреси для перевірки входу в Audience.
2. У розділі Clients створіть OAuth-клієнт типу **Web application**. У **Authorized redirect URIs** додайте `http://localhost:8000/api/auth/google/callback`. Якщо відкриваєте застосунок на `127.0.0.1`, зареєструйте `http://127.0.0.1:8000/api/auth/google/callback` і вкажіть саме цю адресу у змінній `GOOGLE_REDIRECT_URI`. Для сервера в мережі зареєструйте його HTTPS-адресу з тим самим шляхом.
3. Передайте серверу `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` і `GOOGLE_REDIRECT_URI`. Зберігайте секрет лише в конфігурації сервера. Найпростіше – файл `.env` у корені репозиторію (зразок – `.env.example`, файл не додається до Git). `scripts/serve.py` і Docker Compose читають його під час запуску; змінні, уже задані в середовищі процесу, мають пріоритет:

   ```
   GOOGLE_CLIENT_ID=<Client ID>
   GOOGLE_CLIENT_SECRET=<Client secret>
   GOOGLE_REDIRECT_URI=http://localhost:8000/api/auth/google/callback
   ```

   Після запуску сервер друкує рядок «вхід через Google: увімкнено» або перелік змінних, яких бракує.

   За зворотним проксі з TLS сервер має бачити ту саму схему й хост, що в `GOOGLE_REDIRECT_URI`
   (наприклад, uvicorn із `--proxy-headers`), інакше кнопка Google не з'явиться.

4. Відкрийте застосунок на тій самій схемі, хості й порту, які вказано в `GOOGLE_REDIRECT_URI`. Виберіть **Увійти через Google** на екрані входу. Кнопка доступна за повної конфігурації Google і при відкритті застосунку за налаштованою адресою.

## Обліковий запис і права

Створіть локальний обліковий запис на вкладці «Користувачі» або через `scripts/manage_users.py`. Його адреса має збігатися з підтвердженою адресою Gmail або Google Workspace. Під час першого успішного входу застосунок зберігає ідентифікатор Google `sub` у локальному записі. Наступні входи вимагають збігу адреси й `sub`. Права визначає роль локального облікового запису. Адміністратор може припинити доступ, вимкнувши запис.

Застосунок запитує `openid email`, перевіряє підпис і параметри ID-токена та видає власну сесію. Токени Google використовуються лише під час обміну на сервері. Вхід за паролем лишається доступним.

[Google OpenID Connect](https://developers.google.com/identity/openid-connect/openid-connect) · [Перевірка ID-токена](https://developers.google.com/identity/gsi/web/guides/verify-google-id-token) · [Налаштування OAuth-клієнта](https://developers.google.com/identity/protocols/oauth2/web-server#creatingcred)
