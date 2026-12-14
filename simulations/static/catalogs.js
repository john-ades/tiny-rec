import { poster } from "./posters.js";
import { pasta, storefront } from "./art.js";

const fictional = "Fictional profiles supply sample ratings.";
export const demos = {
  recipes: {
    title: "Recipes",
    source: "DummyJSON",
    cover: pasta(),
    copy: "Find your next dish by cuisine, ingredient, or meal.",
    placeholder: "Search recipes, ingredients, cuisines…",
    suggestions: ["Chicken", "Pasta", "Dessert", "Avocado"],
    note: "Recipe photos and aggregate reviews from DummyJSON. " + fictional,
  },
  restaurants: {
    title: "Restaurants",
    source: "UCI",
    cover: storefront(),
    copy: "Explore places to eat across Mexico by taste and budget.",
    placeholder: "Search restaurants, cities, cuisines…",
    suggestions: ["Mexican", "San Luis Potosí", "Pizza", "Cuernavaca"],
    note: "Historical UCI ratings and hours. Storefronts are illustrations.",
  },
  guides: {
    title: "Dev guides",
    source: "tldr-pages",
    unit: "guides",
    copy: "Look up everyday commands for your favorite tools and platforms.",
    placeholder: "Search tools and examples…",
    suggestions: ["Git log", "Docker", "Python", "macOS"],
    note: "English examples adapted from tldr-pages contributors, CC BY 4.0. " + fictional,
    ratings: ["Not useful", "Helpful"],
  },
  music: {
    title: "Music",
    source: "Chinook",
    unit: "tracks",
    copy: "Dig through tracks by genre, artist, album, and playlist.",
    placeholder: "Search tracks, artists, albums…",
    suggestions: ["Metallica", "Jazz", "Queen", "Brazilian"],
    note: "Chinook catalog and simulated purchases. Track metadata only. Covers are illustrations.",
    ratings: ["Skip", "Like"],
  },
  cars: {
    title: "Classic cars",
    source: "UCI Auto MPG",
    unit: "cars",
    copy: "Browse vintage models by fuel economy, year, and engine size.",
    placeholder: "Search makes, models, years…",
    suggestions: ["Toyota", "Ford", "4 cylinders", "1980"],
    note: "Historical UCI measurements. Cars are illustrated. " + fictional,
    ratings: ["Pass", "Shortlist"],
  },
  art: {
    title: "Art gallery",
    source: "Cleveland Museum of Art",
    unit: "works",
    copy: "Tour the collection by medium, culture, and period.",
    placeholder: "Search artworks, artists, materials…",
    suggestions: ["Oil", "Japan", "Landscape", "Portrait"],
    note: "Cleveland Museum of Art Open Access, CC0. " + fictional,
    ratings: ["Less like this", "Favorite"],
  },
  boutique: {
    title: "Boutique",
    source: "Google",
    unit: "products",
    copy: "Pick out accessories and little luxuries from a miniature shop.",
    placeholder: "Search products or categories…",
    suggestions: ["Kitchen", "Watch", "Accessories", "Mug"],
    note: "Google Online Boutique sample catalog. " + fictional,
    ratings: ["Pass", "Want this"],
  },
  careers: {
    title: "Careers",
    source: "O*NET",
    unit: "occupations",
    copy: "Find occupations that share the skills and tasks you enjoy.",
    placeholder: "Search jobs, skills, tasks…",
    suggestions: ["Design", "Software", "Education", "Writing"],
    note: "Adapted from the U.S. Department of Labor’s O*NET 29.3 Database, CC BY 4.0. " + fictional,
    ratings: ["Not for me", "Interested"],
  },
  web: {
    title: "Web archive",
    source: "UCI Microsoft",
    unit: "sections",
    copy: "Explore a snapshot of the early web through anonymous visit patterns.",
    placeholder: "Search sections and paths…",
    suggestions: ["Office", "Windows", "Support", "Visual"],
    note: "Anonymous Microsoft Web Data. Historical sections and visit counts, with related pages based on shared visitors.",
    ratings: ["Skip", "Useful"],
  },
  retail: {
    title: "Gift shop",
    source: "UCI Online Retail",
    unit: "products",
    copy: "Discover gifts and homewares from a British retailer’s order history.",
    placeholder: "Search gifts or product codes…",
    suggestions: ["Heart", "Bag", "Christmas", "White"],
    note: "Historical UCI invoice sample with signed quantities. Product illustrations are decorative.",
    ratings: ["Pass", "Want this"],
  },
  movies: {
    title: "Movies",
    source: "MovieLens",
    unit: "films",
    copy: "Search titles, genres, and tags to find your next film.",
    placeholder: "Search movies, genres, tags…",
    suggestions: ["Toy Story", "Comedy", "Space", "1999"],
    note: "MovieLens Latest Small by GroupLens, for noncommercial research. Illustrations are decorative.",
  },
  news: {
    title: "News",
    source: "EB-NeRD",
    unit: "articles",
    copy: "Read Danish news by section and follow the topics you care about.",
    placeholder: "Search Danish titles and topics…",
    suggestions: ["Sport", "Danmark", "Fodbold", "Politik"],
    note: "Ekstra Bladet research demo. Source exposures and clicks are separate from your activity.",
    ratings: ["Skip", "Interesting"],
  },
};
for (const [app, demo] of Object.entries(demos)) {
  demo.unit ??= app;
  demo.cover ??= poster(app);
}

export function ratingText(app, value) {
  if (value == null) return "Unrated";
  return demos[app].ratings?.[value] ?? "You rated " + value + "/" + (app === "restaurants" ? 2 : 5);
}

export function controls(app, value) {
  const binary = demos[app].ratings;
  const stars = app === "recipes";
  const scales = {
    restaurants: [0, 1, 2],
    recipes: [1, 2, 3, 4, 5],
    movies: Array.from({ length: 10 }, (_, i) => (i + 1) / 2),
  };
  const values = scales[app] ?? [0, 1];
  return values
    .map((v) => {
      const name = binary?.[v] ?? "Rate " + v + " out of " + values.at(-1);
      const label =
        binary?.[v] ?? (stars ? "★" : app === "movies" ? v : ["0 · Poor", "1 · OK", "2 · Great"][v]);
      return `<button value="${v}" aria-pressed="${value === v}" aria-label="${name}" class="${stars && v <= value ? "filled" : ""}">${label}</button>`;
    })
    .join("");
}
