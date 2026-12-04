/** Compile the Rust-produced OpenAPI schemas into reusable Effect decoders. */
import { readFileSync, writeFileSync } from "node:fs";
import { transformSync } from "@babel/core";
import * as Codegen from "effect/Codegen";
import * as JsonSchema from "effect/JsonSchema";
import * as Representation from "effect/SchemaRepresentation";
import * as Schema from "effect/Schema";

const document = Schema.decodeUnknownSync(
  Schema.Struct({
    openapi: Schema.String.check(Schema.isStartingWith("3.1.")),
    components: Schema.Struct({
      schemas: Schema.Record(
        Schema.String,
        Schema.Record(Schema.String, Schema.Unknown),
      ),
    }),
  }),
)(
  JSON.parse(readFileSync(new URL("../openapi.json", import.meta.url), "utf8")),
);

// All roots share one conversion and one reference graph. Schema import refuses
// unsupported constraints instead of substituting weaker validation.
const roots = [
  "JobInfo",
  "JobListItem",
  "HealthResponse",
  "FileStatusEntry",
  "StatusMessageResponse",
] as const;
const properties = Object.fromEntries(
  roots.map((name) => [name, { $ref: `#/components/schemas/${name}` }]),
);
const imported = Representation.fromJsonSchemaDocument(
  JsonSchema.fromSchemaOpenApi3_1({
    type: "object",
    properties,
    required: roots,
    $defs: document.components.schemas,
  }),
  {
    // Explanatory prose remains in the canonical OpenAPI document. The browser
    // carries validation constraints and reference identities only.
    onEnter: ({
      description: _description,
      title: _title,
      examples: _examples,
      ...schema
    }) => schema,
  },
);
// `addSchemas` emits one exported type and runtime schema for every entry of
// `references`, under the component's own name. Passing each name back as a
// same-named `Reference` root only returns that definition's binding, which
// the checks below need.
const representation = Representation.toRepresentation(imported.ast);
const module = new Codegen.Module();
const bindings = module.addSchemas(
  Object.fromEntries(
    Object.keys(representation.references).map((name) => [
      name,
      { _tag: "Reference", $ref: name } satisfies Representation.Reference,
    ]),
  ),
  { references: representation.references },
);
// The compiler checks that each runtime schema is a `Schema.Codec` of its
// exported type. effect 4.2 no longer annotates the constant with
// `Schema.Codec<Name>`, so the module states the check once per definition.
const schemaNamespace = Codegen.importNamespace("effect/Schema", "Schema");
for (const binding of bindings.values()) {
  module.add(Codegen.code`${binding} satisfies ${schemaNamespace}.Codec<${binding}>;`);
}
const source = [
  "/** Generated from openapi.json. Regenerate through npm run generate:decoders. */",
  module.print(),
].join("\n\n");
// The existing Babel toolchain prints readable TypeScript without stripping it.
const formatted = Schema.decodeUnknownSync(Schema.Struct({ code: Schema.String }))(
  transformSync(source, {
    filename: "decoders.ts",
    configFile: false,
    babelrc: false,
    parserOpts: { plugins: ["typescript"] },
    generatorOpts: { compact: false },
  }),
);
writeFileSync(new URL("../src/generated/decoders.ts", import.meta.url), formatted.code + "\n");
