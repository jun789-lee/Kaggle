# Built a Telegram bot for March Mania 2026. It tracks your submission live

- **작성자**: Pizzaboi
- **작성일**: 2026-03-20
- **추천수**: 24
- **원본 URL**: https://www.kaggle.com/competitions/march-machine-learning-mania-2026/discussion/683355

---

Hi all,

  I got tired of manually checking which games Kaggle had already processed, how my Brier moved,
  and what my bracket looked like after each result, so I built a Telegram bot for this
  competition:

  https://t.me/Kaggle_monitor_bot

  You send it your Kaggle submission CSV once, and then it tracks your bracket live.

  What it currently does:

  - tracks NCAA tournament results
  - updates your current Brier as games finish
  - shows your rank among bot users
  - sends personalized result updates based on your own picks
  - shows Today / Yesterday views with your predictions
  - generates bracket images for men’s and women’s tournaments

  The part I find most useful is that it’s personalized to your uploaded submission, so it’s
  much easier to follow than a generic scoreboard.

  A few examples of what it tells you:

  - whether you got a game right or wrong
  - how your Brier changed from that game
  - how your pick compared to the rest of the bot users
  - what your projected bracket currently looks like

  If you try it, I’d love feedback on:

  - bugs
  - missing features
  - UI ideas
  - anything that would make it more useful during the tournament

  If there’s interest, I can also share some implementation details later.